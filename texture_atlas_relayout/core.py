"""Pixel geometry, packing and image processing shared by preview and export."""

from dataclasses import dataclass
import math
import struct
import zlib

import numpy as np


class AtlasError(ValueError):
    pass


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self):
        return self.x + self.w

    @property
    def top(self):
        return self.y + self.h

    def contains(self, other):
        return (self.x <= other.x and self.y <= other.y
                and self.right >= other.right and self.top >= other.top)

    def overlaps(self, other):
        return (self.x < other.right and other.x < self.right
                and self.y < other.top and other.y < self.top)

    def pad(self, amount):
        return Rect(self.x - amount, self.y - amount,
                    self.w + 2 * amount, self.h + 2 * amount)

    def as_list(self):
        return [self.x, self.y, self.w, self.h]


@dataclass(frozen=True)
class Placement:
    rect: Rect
    turns: int = 0
    angle: float = 0.0

    @property
    def center(self):
        return np.array((self.rect.x + self.rect.w / 2, self.rect.y + self.rect.h / 2))

    def rotate(self, points, inverse=False):
        if not self.angle:
            return np.asarray(points)
        angle = -self.angle if inverse else self.angle
        c, s = math.cos(angle), math.sin(angle)
        return (np.asarray(points) - self.center) @ ((c, s), (-s, c)) + self.center

    def corners(self):
        r = self.rect
        return self.rotate(((r.x, r.y), (r.right, r.y), (r.right, r.top), (r.x, r.top)))

    @property
    def bounds(self):
        if not self.angle:
            return self.rect
        corners = self.corners()
        x, y = np.floor(corners.min(axis=0) + 1e-8).astype(int)
        right, top = np.ceil(corners.max(axis=0) - 1e-8).astype(int)
        return Rect(int(x), int(y), int(right-x), int(top-y))

    def project(self, points, source, atlas_size):
        x = (points[:, 0] - source.x) / source.w
        y = (points[:, 1] - source.y) / source.h
        u, v = ((x, y), (1 - y, x), (1 - x, 1 - y), (y, 1 - x))[self.turns]
        return self.rotate(np.column_stack((self.rect.x + u * self.rect.w,
                                            self.rect.y + v * self.rect.h))) / atlas_size


def _subtract(free, used):
    pieces = []
    for rect in free:
        if not rect.overlaps(used):
            pieces.append(rect)
            continue
        for piece in (
            Rect(rect.x, rect.y, used.x - rect.x, rect.h),
            Rect(used.right, rect.y, rect.right - used.right, rect.h),
            Rect(rect.x, rect.y, rect.w, used.y - rect.y),
            Rect(rect.x, used.top, rect.w, rect.top - used.top),
        ):
            if piece.w > 0 and piece.h > 0:
                pieces.append(piece)
    unique = list(dict.fromkeys(pieces))
    return [p for p in unique if not any(q != p and q.contains(p) for q in unique)]


def pack(size, padding, locked, movable, rotate=False, shrink=False, quality="STANDARD", fill=False):
    bounds = Rect(0, 0, *size)
    free = [bounds]
    occupied = {}
    fixed = {}
    for key, (name, rect) in locked.items():
        outer = rect.pad(padding)
        # At the canvas edge there is no neighboring block on that side.
        if not bounds.contains(rect):
            raise AtlasError(f"锁定区域越界：{name}")
        clipped_x, clipped_y = max(0, outer.x), max(0, outer.y)
        outer = Rect(clipped_x, clipped_y, min(size[0], outer.right) - clipped_x,
                     min(size[1], outer.top) - clipped_y)
        for other_name, other in occupied.values():
            if other.overlaps(outer):
                raise AtlasError(f"锁定区域或边距冲突：{name} / {other_name}")
        occupied[key] = name, outer
        fixed[key] = Placement(rect)
        free = _subtract(free, outer)

    orders = (
        lambda r: (-r.w * r.h, -max(r.w, r.h)),
        lambda r: (-max(r.w, r.h), -min(r.w, r.h)),
        lambda r: (-r.h, -r.w),
        lambda r: (-r.w, -r.h),
    )[:{"FAST": 1, "STANDARD": 2, "FINE": 4}[quality]]
    strategies = [(order, "SHORT") for order in orders]
    if quality != "FAST":
        strategies += [(order, "AREA") for order in orders]
    if quality == "FINE":
        strategies += [(order, "BOTTOM") for order in orders]
    scales = [1.0]
    if shrink:
        scales += [i / 100 for i in range(95, 4, -5)] + [0.01]
    missing = []
    def try_scale(scale):
        nonlocal missing
        successful = []
        for order, strategy in strategies:
            spaces = free
            result = fixed.copy()
            missing = []
            for key in sorted(movable, key=lambda k: (order(movable[k][1]), k)):
                name, rect = movable[key]
                width, height = max(1, round(rect.w * scale)), max(1, round(rect.h * scale))
                orientations = [(width, height, 0)]
                if rotate and width != height:
                    orientations.append((height, width, 1))
                choices = []
                for space in spaces:
                    for w, h, turns in orientations:
                        dx, dy = space.w - w - 2 * padding, space.h - h - 2 * padding
                        if dx >= 0 and dy >= 0:
                            if strategy == "AREA":
                                score = (space.w * space.h - (w+2*padding)*(h+2*padding),
                                         min(dx, dy))
                            elif strategy == "BOTTOM":
                                score = (space.y + h, space.x + w)
                            else:
                                score = (min(dx, dy), max(dx, dy))
                            choices.append((*score, space.y, space.x, turns, w, h))
                if not choices:
                    missing.append(name)
                    continue
                _, _, y, x, turns, w, h = min(choices)
                target = Rect(x + padding, y + padding, w, h)
                result[key] = Placement(target, turns)
                spaces = _subtract(spaces, target.pad(padding))
            if not missing:
                successful.append(result)
        if successful:
            return min(successful, key=lambda layout:
                       max(p.rect.right for p in layout.values())
                       * max(p.rect.top for p in layout.values()))
        return None

    if not movable:
        return fixed
    for scale in scales:
        best = try_scale(scale)
        if best is None:
            continue
        if fill:
            area = sum(rect.w*rect.h for _, rect in movable.values())
            high = math.sqrt((size[0]*size[1] - sum(rect.w*rect.h for _, rect in locked.values())) / area)
            low = scale
            for _ in range(8):
                if high - low < 0.005:
                    break
                trial = (low + high) / 2
                candidate = try_scale(trial)
                if candidate is None:
                    high = trial
                else:
                    best, low = candidate, trial
        return best
    raise AtlasError("图集放不下，请放大画布、减少边距或允许缩小。未排入：" + "、".join(missing))


def _srgb_to_linear(value):
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(value):
    return np.where(value <= 0.0031308, value * 12.92,
                    1.055 * np.maximum(value, 0) ** (1 / 2.4) - 0.055)


def _resample_axis(values, size, axis):
    source = np.moveaxis(values, axis, 0)
    if len(source) == size:
        return values
    edges = np.linspace(0, len(source), size + 1)
    offsets = edges.astype(int)
    fraction = (edges - offsets).reshape((-1,) + (1,) * (source.ndim - 1))
    integral = np.concatenate((np.zeros_like(source[:1]), np.cumsum(source, axis=0)))
    samples = integral[offsets] + fraction * source[np.minimum(offsets, len(source) - 1)]
    return np.moveaxis(np.diff(samples, axis=0) * size / len(source), 0, axis)


def _resize(pixels, width, height):
    if pixels.shape[:2] == (height, width):
        return pixels
    normalized = pixels.astype(np.float32) / 255
    normalized[..., :3] = _srgb_to_linear(normalized[..., :3]) * normalized[..., 3:4]
    result = _resample_axis(_resample_axis(normalized, width, 1), height, 0)
    alpha = result[..., 3:4]
    rgb = np.divide(result[..., :3], alpha, out=np.zeros_like(result[..., :3]), where=alpha > 1e-6)
    result[..., :3] = _linear_to_srgb(rgb)
    return np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def polygon_edges(polygon):
    return np.stack((polygon, np.roll(polygon, -1, axis=0)), axis=1)


def point_membership(points, edges):
    start, end = edges[:, 0], edges[:, 1]
    edge = end - start
    vertical = edge[:, 1] != 0
    slopes = np.divide(edge[:, 0], edge[:, 1], out=np.zeros(len(edge)), where=vertical)
    lower, upper = np.minimum(start, end) - 0.0001, np.maximum(start, end) + 0.0001
    tolerance = 0.0001 * np.maximum(1, np.linalg.norm(edge, axis=1))
    inside = np.empty(len(points), dtype=bool)
    boundary = np.empty(len(points), dtype=bool)
    batch = max(1, 120000 // max(1, len(edges)))
    for i in range(0, len(points), batch):
        section = slice(i, i + batch)
        x, y = points[section].T[:, :, None]
        dx, dy = x - start[:, 0], y - start[:, 1]
        boundary[section] = np.any((np.abs(dx*edge[:, 1] - dy*edge[:, 0]) <= tolerance)
                                   & (x >= lower[:, 0]) & (x <= upper[:, 0])
                                   & (y >= lower[:, 1]) & (y <= upper[:, 1]), axis=1)
        crosses = ((start[:, 1] > y) != (end[:, 1] > y)) & (x < start[:, 0] + dy*slopes)
        inside[section] = np.logical_xor.reduce(crosses, axis=1)
    return inside | boundary, boundary


def contains_face(edges, points):
    if edges is None:
        return True
    if not point_membership(points, edges)[0].all():
        return False
    starts, ends = edges[:, 0], edges[:, 1]
    offsets = ends - starts
    for start, end in zip(points, np.roll(points, -1, axis=0)):
        edge = end - start
        divisor = _cross(edge, offsets)
        valid = np.abs(divisor) > 1e-9
        if not valid.any():
            continue
        delta = starts[valid] - start
        t = _cross(delta, offsets[valid]) / divisor[valid]
        u = _cross(delta, edge) / divisor[valid]
        cuts = np.sort(np.r_[0, 1, t[(t > 0) & (t < 1) & (u >= 0) & (u <= 1)]])
        midpoints = (cuts[:-1] + cuts[1:]) / 2
        if not point_membership(start + midpoints[:, None] * edge, edges)[0].all():
            return False
    # A UV face can enclose a hole without crossing its boundary.
    samples = np.concatenate((starts, (starts + ends) * 0.5))
    inside, boundary = point_membership(samples, polygon_edges(points))
    return not np.any(inside & ~boundary)


def lasso_mask(rect, edges):
    result = np.ones((rect.h, rect.w), dtype=bool)
    if edges is None:
        return result
    result.fill(False)
    starts, ends = edges[:, 0], edges[:, 1]
    for row in range(rect.h):
        y = rect.y + row + 0.5
        crosses = (starts[:, 1] > y) != (ends[:, 1] > y)
        start, end = starts[crosses], ends[crosses]
        intersections = np.sort(start[:, 0] + (y - start[:, 1]) *
                                (end[:, 0] - start[:, 0]) / (end[:, 1] - start[:, 1]))
        for left, right in zip(intersections[::2], intersections[1::2]):
            first = max(0, math.ceil(left - rect.x - 0.5))
            last = min(rect.w, math.ceil(right - rect.x - 0.5))
            if first < last:
                result[row, first:last] = True
    return result


def lasso_pixels(pixels, rect, edges):
    if edges is None:
        return pixels
    result = pixels.copy()
    result[~lasso_mask(rect, edges)] = 0
    return result


def face_sample_mask(points, centers):
    # Bilinear filtering can use a texel up to one pixel from its center.
    face = polygon_edges(points)
    sampled, _ = point_membership(centers, face)
    low, high = centers - 1, centers + 1
    for start, end in face:
        near = np.zeros(len(centers))
        far = np.ones(len(centers))
        for axis, delta in enumerate(end - start):
            if abs(delta) < 1e-9:
                far[(start[axis] < low[:, axis]) | (start[axis] > high[:, axis])] = -1
                continue
            a = (low[:, axis] - start[axis]) / delta
            b = (high[:, axis] - start[axis]) / delta
            near = np.maximum(near, np.minimum(a, b))
            far = np.minimum(far, np.maximum(a, b))
        sampled |= near <= far
    return sampled


def compose(size, layout, regions, image_pixels, dilation):
    atlas = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    for key, placement in layout.items():
        image, rect, *selection = regions[key]
        pixels = image_pixels[image][rect.y:rect.top, rect.x:rect.right]
        if selection:
            pixels = lasso_pixels(pixels, rect, selection[0])
            if len(selection) > 1 and selection[1] is not None:
                pixels = pixels.copy()
                pixels[~selection[1]] = 0
        pixels = np.rot90(pixels, -placement.turns)
        dest = placement.bounds
        left, bottom = max(0, dest.x), max(0, dest.y)
        right, top = min(size[0], dest.right), min(size[1], dest.top)
        if left >= right or bottom >= top:
            continue
        resized = _resize(pixels, placement.rect.w, placement.rect.h)
        if placement.angle:
            resized = _rotate_pixels(resized, placement, dest)
        atlas[bottom:top, left:right] = resized[bottom-dest.y:top-dest.y, left-dest.x:right-dest.x]
        if dilation and (left, bottom, right, top) == (dest.x, dest.y, dest.right, dest.top):
            _dilate_border(atlas, dest, dilation)
    return atlas


def _rotate_pixels(pixels, placement, bounds):
    output = np.zeros((bounds.h, bounds.w, 4), dtype=np.uint8)
    rect = placement.rect
    grid_x = np.arange(bounds.x, bounds.right) + 0.5
    for y in range(0, bounds.h, 96):
        rows = min(96, bounds.h-y)
        grid = np.stack(np.meshgrid(grid_x, np.arange(bounds.y+y, bounds.y+y+rows)+0.5), axis=-1)
        local = placement.rotate(grid, inverse=True) - (rect.x, rect.y)
        inside = np.all((local >= 0) & (local < (rect.w, rect.h)), axis=-1)
        coords = np.clip(local[inside] - 0.5, (0, 0), (rect.w-1, rect.h-1))
        left, bottom = coords.astype(int).T
        right, top = np.minimum(left+1, rect.w-1), np.minimum(bottom+1, rect.h-1)
        dx, dy = (coords - np.column_stack((left, bottom))).T
        rgba = np.zeros((len(coords), 4))
        for ix, iy, weight in ((left, bottom, (1-dx)*(1-dy)), (right, bottom, dx*(1-dy)),
                               (left, top, (1-dx)*dy), (right, top, dx*dy)):
            values = pixels[iy, ix].astype(float)/255
            rgba[:, :3] += values[:, :3] * values[:, 3:4] * weight[:, None]
            rgba[:, 3] += values[:, 3] * weight
        np.divide(rgba[:, :3], rgba[:, 3:4], out=rgba[:, :3], where=rgba[:, 3:4] > 0)
        output[y:y+rows][inside] = np.round(np.clip(rgba, 0, 1)*255).astype(np.uint8)
    return output


def _dilate_border(atlas, rect, radius):
    outer = rect.pad(radius)
    x, y = max(0, outer.x), max(0, outer.y)
    right, top = min(atlas.shape[1], outer.right), min(atlas.shape[0], outer.top)
    pixels = atlas[y:top, x:right]
    known = pixels[..., 3] > 0
    original = np.zeros(known.shape, dtype=bool)
    original[rect.y-y:rect.top-y, rect.x-x:rect.right-x] = True
    if not known.any():
        return
    colors = pixels[..., :3].copy()
    for _ in range(radius):
        previous, previous_rgb = known.copy(), colors.copy()
        for dst, src in (
            (np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]),
            (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:]),
        ):
            take = ~known[dst] & previous[src]
            colors[dst][take] = previous_rgb[src][take]
            known[dst][take] = True
    fill = known & ~original
    pixels[..., :3][fill] = colors[fill]


def png_bytes(pixels):
    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload)))
    height, width = pixels.shape[:2]
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels[::-1])
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"sRGB", b"\0")
            + chunk(b"IDAT", zlib.compress(rows, 3)) + chunk(b"IEND", b""))
