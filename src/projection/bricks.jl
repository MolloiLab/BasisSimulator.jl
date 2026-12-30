# =============================================================================
# Bricks: the label volume in the order the projector reads it
# =============================================================================
# An array keeps x-neighbours together and puts z-neighbours a whole slice apart, so a ray along x or
# y crosses the volume in one of two very different ways: on a GPU the oblique views of a 1600 × 1400
# × 200 volume took 2.6 times as long as the views along y. The projector's kernels read the labels
# from 4 × 4 × 4 bricks instead (64 labels in a row, one memory transaction), where every direction is
# as local as any other and all views take about the same time. The labels are the same, and so are the
# path lengths.

const _BRICK_LOG2 = Int32(2)

_bricks_along(n) = (Int32(n) + Int32(3)) >> _BRICK_LOG2

# The position of voxel (i, j, k) in the bricks of a volume `nbx` bricks wide and `nbxy` to a layer.
@inline function _brick_index(i::Int32, j::Int32, k::Int32, nbx::Int32, nbxy::Int32)
    i0 = i - Int32(1)
    j0 = j - Int32(1)
    k0 = k - Int32(1)
    m = Int32(3)
    brick = Int(k0 >> _BRICK_LOG2) * Int(nbxy) +
        Int((j0 >> _BRICK_LOG2) * nbx + (i0 >> _BRICK_LOG2))
    voxel = ((k0 & m) << Int32(4)) | ((j0 & m) << Int32(2)) | (i0 & m)
    return (brick << 6) + Int(voxel) + 1
end

# The volume's labels in bricks, padded with zeros to whole bricks (never read: the walk stays inside
# the volume). A copy per projection: about 1 % of a projection's time, and one byte per voxel of
# memory, released after it.
function _bricks(mask::AbstractArray{<:Unsigned, 3})
    nx, ny, nz = Int32.(size(mask))
    nbx = _bricks_along(nx)
    nbxy = nbx * _bricks_along(ny)
    bricks = similar(mask, 64 * Int(nbxy) * Int(_bricks_along(nz)))
    fill!(bricks, zero(eltype(mask)))
    let bricks = bricks,
        mask = mask,
        nx = nx,
        nxy = Int(nx) * Int(ny),
        nbx = nbx,
        nbxy = nbxy
        _foreachindex(mask) do idx
            k, ij = divrem(idx - 1, nxy)
            j, i = divrem(ij % Int32, nx)
            q = _brick_index(i + Int32(1), j + Int32(1), (k % Int32) + Int32(1), nbx, nbxy)
            @inbounds bricks[q] = mask[idx]
        end
    end
    return bricks
end
