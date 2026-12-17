"""Measure width and continuity of 2-D basement-membrane masks on a CPU."""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize


NX_IMAGE = 'entry1/measurement/event1/image1/image_2d'
NX_MASK = 'entry1/measurement/event2/image1/image_2d'


def axis_step_nm(axis):
    """Pixel size in nm along one axis of a NeXus image."""
    units = axis.attrs.get('units', '')
    if isinstance(units, bytes):
        units = units.decode()
    scale = {'nm': 1, 'um': 1000, 'µm': 1000, 'μm': 1000}.get(units)
    steps = np.diff(axis[:])
    if scale is None or not len(steps) or not np.allclose(steps, steps[0]) or steps[0] == 0:
        raise ValueError(f'Unsupported pixel calibration in {axis.name}')
    return abs(float(steps[0])) * scale


def load_input(path, pixel_nm, image_path):
    """Return the mask, its pixel size in nm (row, column), the image if there is one, and where the image came from."""
    if path.suffix.lower() == '.nxs':
        with h5py.File(path) as file:
            group = file.get(NX_MASK)
            if group is None:
                raise ValueError(f'No annotation in {path.name}')
            mask = group['real'][:]
            spacing = axis_step_nm(group['axis_j']), axis_step_nm(group['axis_i'])
            image = file[NX_IMAGE]['real'][:]
        image_source = 'embedded_neXus_image'
    else:
        if pixel_nm is None:
            raise ValueError('Provide --pixel-nm for a predicted mask.')
        if path.suffix.lower() == '.npy':
            mask = np.load(path, allow_pickle=False)
        else:
            with Image.open(path) as mask_image:
                if getattr(mask_image, 'n_frames', 1) != 1:
                    raise ValueError('Use a single 2-D mask per file.')
                mask = np.asarray(mask_image)
        spacing = pixel_nm, pixel_nm
        image, image_source = None, 'mask_only'
    if mask.ndim != 2 or not np.isin(mask, (0, 1, 255)).all():
        raise ValueError('Expected a 2-D binary mask with values 0/1 or 0/255.')
    if image_path:
        with Image.open(image_path) as raw:
            image = np.asarray(raw.convert('L'))
        image_source = 'user_supplied_image'
    if image is not None and image.shape != mask.shape:
        raise ValueError('Image and mask must have matching, aligned pixel grids.')
    return mask.astype(bool), spacing, image, image_source


def centerline_geometry(mask, spacing):
    """Return the labelled pieces of the mask, its centre line, the length of each piece in nm, and the line ends."""
    labels, count = ndi.label(mask, np.ones((3, 3)))
    centerline = skeletonize(mask)
    p = np.pad(centerline, 1)
    pixels = p[1:-1, 1:-1]
    degree = np.zeros(mask.shape, dtype=np.uint8)
    lengths = np.zeros(count + 1)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        h, w = mask.shape
        neighbor = p[1+dy:1+dy+h, 1+dx:1+dx+w]
        links = pixels & neighbor
        if dx and dy:
            links &= ~(p[2:2+h, 1:1+w] | p[1:1+h, 1+dx:1+dx+w])
        rows, cols = np.nonzero(links)
        degree[rows, cols] += 1
        degree[rows + dy, cols + dx] += 1
        step = np.hypot(dy * spacing[0], dx * spacing[1])
        lengths += np.bincount(labels[rows, cols], minlength=count + 1) * step
    endpoints = np.argwhere(degree == 1)
    return labels, centerline, lengths, endpoints


def endpoints_inside_image(endpoints, shape):
    """True for line ends that are not on the image border."""
    return ((endpoints > 0) & (endpoints < np.array(shape) - 1)).all(axis=1)


def endpoint_direction(padded_centerline, endpoint, spacing, trace_nm):
    """Fit an outward tangent to the unbranched path behind an endpoint."""
    offsets = [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if (y, x) != (0, 0)]
    path = [tuple(endpoint + 1)]
    walked_nm = 0.0
    while walked_nm < trace_nm:
        y, x = path[-1]
        neighbors = []
        for dy, dx in offsets:
            neighbor = (y + dy, x + dx)
            if not padded_centerline[neighbor] or (len(path) > 1 and neighbor == path[-2]):
                continue
            if dy and dx and (padded_centerline[y + dy, x] or padded_centerline[y, x + dx]):
                continue
            neighbors.append(neighbor)
        if len(neighbors) != 1:
            break
        next_y, next_x = neighbors[0]
        walked_nm += np.hypot((next_y - y) * spacing[0], (next_x - x) * spacing[1])
        path.append(neighbors[0])
    # A short spur ending at a junction gives too little support for a direction.
    if len(path) < 3 or walked_nm < trace_nm / 2:
        return None
    points = (np.array(path) - path[0]) * spacing
    direction = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0]
    return direction if np.dot(direction, -points[-1]) > 0 else -direction


def unmarked_span_nm(labels, a, b, endpoint_distance_nm):
    """Estimate the background span along a straight line between two tips."""
    samples = 4 * int(np.max(np.abs(b - a))) + 1
    rows, cols = np.rint(np.linspace(a, b, samples)).astype(int).T
    crossed = labels[rows, cols]
    transitions = np.r_[True, crossed[1:] != crossed[:-1]]
    # Allow one background run, with only the two endpoint components on either side.
    if not np.array_equal(crossed[transitions], [crossed[0], 0, crossed[-1]]):
        return None
    return np.count_nonzero(crossed == 0) * endpoint_distance_nm / (samples - 1)


def candidate_gaps(labels, centerline, endpoints, spacing, max_gap_nm):
    if not np.isfinite(max_gap_nm) or max_gap_nm < 0:
        raise ValueError('The gap search limit must be nonnegative and finite.')
    if len(endpoints) < 2 or max_gap_nm == 0:
        return []
    trace_nm = max(60.0, 4 * max(spacing))
    padded_centerline = np.pad(centerline, 1)
    directions = [endpoint_direction(padded_centerline, point, spacing, trace_nm)
                  for point in endpoints]
    positions_nm = endpoints * spacing
    candidates = []
    for i, j in sorted(cKDTree(positions_nm).query_pairs(max_gap_nm)):
        a, b = endpoints[[i, j]]
        if directions[i] is None or directions[j] is None or labels[tuple(a)] == labels[tuple(b)]:
            continue
        delta = positions_nm[j] - positions_nm[i]
        endpoint_distance = float(np.linalg.norm(delta))
        unit = delta / endpoint_distance
        cosines = [np.dot(directions[i], unit), np.dot(directions[j], -unit)]
        angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
        if max(angles) > 45:
            continue
        span = unmarked_span_nm(labels, a, b, endpoint_distance)
        if span is None:
            continue
        # Prefer tangent alignment. Distance breaks close geometric matches softly.
        cost = angles.mean() / 45 + 0.25 * np.log1p(endpoint_distance / trace_nm)
        candidates.append((cost, i, j, endpoint_distance, span, *angles))

    best_partner = {}
    results = []
    for cost, i, j, endpoint_distance, span, angle_a, angle_b in sorted(candidates):
        best_partner.setdefault(i, j)
        best_partner.setdefault(j, i)
        if best_partner[i] == j and best_partner[j] == i:
            a, b = endpoints[[i, j]]
            results.append((*a, *b, labels[tuple(a)], labels[tuple(b)],
                            round(endpoint_distance, 4), round(span, 4),
                            round(angle_a, 2), round(angle_b, 2), round(cost, 4)))
    return results


def measure_traced_continuity(vertices, spacing, image_shape=None):
    """Measure reviewed boundary traces in pixel coordinates, independent of mask gaps."""
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (2,) or not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('Enter positive row and column pixel sizes in nanometres.')
    traces = {}
    for vertex in vertices:
        trace_id = vertex['trace_id'].strip()
        point = (float(vertex['row']), float(vertex['column']))
        state = vertex['state_to_next'].strip().lower()
        if not trace_id or not np.isfinite(point).all() or min(point) < 0:
            raise ValueError('Enter a trace ID and finite, nonnegative row and column coordinates.')
        if image_shape is not None and np.any(np.asarray(point) > np.array(image_shape[:2]) - 1):
            raise ValueError(f'Trace {trace_id} has a vertex outside the original image.')
        traces.setdefault(trace_id, []).append((point, state))
    if not traces:
        raise ValueError('Enter at least one boundary trace.')

    results = []
    for trace_id, points_and_states in traces.items():
        points, states = zip(*points_and_states)
        allowed = {'present', 'absent', 'unclear'}
        if len(points) < 2 or states[-1] or any(state not in allowed for state in states[:-1]):
            raise ValueError(f'{trace_id}: label each segment present, absent, or unclear. Leave the final state blank.')
        lengths = np.linalg.norm(np.diff(points, axis=0) * spacing, axis=1) / 1000
        if (lengths <= 0).any():
            raise ValueError(f'{trace_id}: remove duplicate consecutive vertices.')

        segment_states = np.asarray(states[:-1])
        present, absent, unclear = (float(lengths[segment_states == state].sum())
                                    for state in ('present', 'absent', 'unclear'))
        assessed = present + absent

        # Consecutive absent segments are one interruption, even across a closed trace's seam.
        runs = [state for i, state in enumerate(states[:-1]) if i == 0 or state != states[i - 1]]
        closed = points[0] == points[-1]
        if closed and len(runs) > 1 and runs[0] == runs[-1]:
            runs.pop()
        bounded = 0
        for i, state in enumerate(runs):
            if state == 'absent' and (closed or 0 < i < len(runs) - 1):
                after = runs[(i + 1) % len(runs)]
                bounded += int(runs[i - 1] == 'present' and after == 'present')

        results.append({
            'trace_id': trace_id,
            'traced_length_um': assessed + unclear,
            'assessed_length_um': assessed,
            'present_length_um': present,
            'absent_length_um': absent,
            'unclear_length_um': unclear,
            'coverage_percent': 100 * present / assessed if assessed else None,
            'bounded_breaks': bounded,
            'other_absent_runs': runs.count('absent') - bounded,
            'bounded_breaks_per_100_um': 100 * bounded / assessed if assessed else None,
        })
    return results


def write_csv(path, header, rows):
    """Write rows to a CSV file."""
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def analyze(path, args):
    mask, spacing, image, image_source = load_input(path, args.pixel_nm, args.image)
    labels, centerline, lengths, endpoints = centerline_geometry(mask, spacing)
    rows, cols = np.nonzero(centerline)
    # Pad so that distances at the frame boundary are explicit. Exclude those
    # possibly clipped width measurements from the summary and sample table.
    distances = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1]
    frame_dist = (np.minimum(rows + 1, mask.shape[0] - rows) * spacing[0],
                  np.minimum(cols + 1, mask.shape[1] - cols) * spacing[1])
    keep = distances[rows, cols] < np.minimum(*frame_dist)
    rows, cols = rows[keep], cols[keep]
    widths = 2 * distances[rows, cols]
    sample_labels = labels[rows, cols]
    interior = endpoints_inside_image(endpoints, mask.shape)
    interior_count = int(interior.sum())
    gaps = candidate_gaps(labels, centerline, endpoints[interior], spacing, args.max_gap_nm)

    folder = args.output / path.stem
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / 'width_samples.csv', ['row', 'column', 'component', 'mask_width_nm'],
              zip(rows, cols, sample_labels, widths.round(4)))
    write_csv(folder / 'components.csv', ['component', 'centerline_length_um'],
              ((i, round(length / 1000, 5)) for i, length in enumerate(lengths) if i))
    write_csv(folder / 'endpoints.csv', ['row', 'column', 'component', 'location'],
              ((row, col, labels[row, col], 'inside_image' if inside else 'image_edge')
               for (row, col), inside in zip(endpoints, interior)))
    write_csv(folder / 'candidate_gaps.csv',
              ['row_a', 'column_a', 'row_b', 'column_b', 'component_a', 'component_b',
               'endpoint_distance_nm', 'unmarked_span_nm', 'angle_a_deg', 'angle_b_deg', 'match_cost'], gaps)
    percentiles = np.percentile(widths, [10, 50, 90]).round(4) if widths.size else ('', '', '')
    write_csv(folder / 'summary.csv',
              ['image_id', 'row_nm', 'column_nm', 'components', 'centerline_length_um',
               'interior_endpoints', 'edge_endpoints',
               'mask_width_p10_nm', 'mask_width_median_nm', 'mask_width_p90_nm',
               'width_samples', 'candidate_gaps', 'gap_limit_nm', 'overlay_background'],
              [(path.stem, *spacing, len(lengths) - 1, lengths.sum() / 1000,
                interior_count, len(endpoints) - interior_count,
                *percentiles, len(widths), len(gaps), args.max_gap_nm, image_source)])

    background = image if image is not None else np.zeros(mask.shape, dtype=np.uint8)
    rgb = np.repeat(background[..., None], 3, axis=2)
    rgb[mask] = (225, 82, 60)
    rgb[centerline] = (75, 225, 255)
    overlay = Image.fromarray(rgb)
    draw = ImageDraw.Draw(overlay)
    for ar, ac, br, bc, *_ in gaps:
        draw.line((int(ac), int(ar), int(bc), int(br)), fill=(255, 239, 60), width=2)
    overlay.save(folder / 'overlay.png')
    print(f'{path.stem}: {len(lengths) - 1} connected components, {len(gaps)} candidate gaps')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('masks', nargs='+', type=Path, help='Annotated NeXus files or binary PNG/TIFF/NPY masks')
    parser.add_argument('--output', type=Path, default=Path('membrane_results'))
    parser.add_argument('--pixel-nm', type=float, help='Square pixel size for binary masks')
    parser.add_argument('--image', type=Path, help='Optional aligned grayscale image for one mask')
    parser.add_argument('--max-gap-nm', type=float, default=100, help='Candidate gap distance limit, 0 to disable')
    args = parser.parse_args()
    if args.image and len(args.masks) != 1:
        parser.error('--image accepts only one mask.')
    if args.pixel_nm is not None and (not np.isfinite(args.pixel_nm) or args.pixel_nm <= 0):
        parser.error('--pixel-nm must be positive and finite.')
    if not np.isfinite(args.max_gap_nm) or args.max_gap_nm < 0:
        parser.error('--max-gap-nm must be nonnegative and finite.')
    if len({path.stem.casefold() for path in args.masks}) != len(args.masks):
        parser.error('Input masks must have distinct filenames.')
    for path in args.masks:
        try:
            analyze(path, args)
        except (OSError, ValueError) as error:
            parser.exit(1, f'{path}: {error}\n')


if __name__ == '__main__':
    main()
