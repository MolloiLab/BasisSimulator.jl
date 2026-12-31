# =============================================================================
# Exact transpose of the monochromatic distance-driven projector
# =============================================================================

export dd_backproject!

const _DD_BP_Z_TILE = Int32(4)

# What the walk needs of every detector column at every view, `columns[k, col, angle]`: its footprint on
# the iso-plane (k = 1, 2), its magnification to the iso-plane (3), and what `_dd_row_setup` makes of
# it in every row: the coefficient of a row at the height `z` over the source is `√(z² + c₄)·c₅`. A voxel
# meets the same columns as its neighbours, so they are worked out once.
function _dd_column_table(
    volume::AbstractArray{T, 3},
    nc,
    na,
    sp,
    dc,
    du,
    dv,
    mag,
    ps,
    prm,
    cc,
    dγ,
    vsx,
    vsy,
) where {T}
    columns = similar(volume, T, 5, Int(nc), Int(na))
    _foreachindex(view(columns, 1, :, :)) do idx
        q = Int32(idx - 1)
        col = q % nc + Int32(1)
        angle = q ÷ nc + Int32(1)
        o = one(T)
        # the grid's extent does not enter what is kept here
        setup = _dd_col_setup(
            col,
            sp[1, angle],
            sp[2, angle],
            sp[3, angle],
            dc[1, angle],
            dc[2, angle],
            du[1, angle],
            du[2, angle],
            mag,
            ps,
            cc,
            Int32(1),
            Int32(1),
            o,
            o,
            vsx,
            vsy,
            true,
            dγ,
        )
        s_long, width, deltaT, scale, v_long = setup[3],
            setup[7],
            setup[8],
            setup[9],
            setup[14]
        height = abs(scale * prm * dv[3, angle])
        columns[1, col, angle] = setup[5]
        columns[2, col, angle] = setup[6]
        columns[3, col, angle] = scale
        columns[4, col, angle] = fma(deltaT, deltaT, s_long * s_long)
        columns[5, col, angle] = width > T(1.0e-12) && height > T(1.0e-12) ?
            v_long / (abs(s_long) * width * height) :
            zero(T)
    end
    return columns
end

@inline function _dd_project_point(
    x::T,
    y::T,
    z::T,
    sx::T,
    sy::T,
    sz::T,
    dcx::T,
    dcy::T,
    dcz::T,
    ux::T,
    uy::T,
    uz::T,
    vx::T,
    vy::T,
    vz::T,
    pixel_mag::T,
    pixel_row_mag::T,
    col_center::T,
    row_center::T,
    arc_det::Bool,
    dγ::T,
) where {T}
    svx = x - sx
    svy = y - sy
    svz = z - sz
    sdx = dcx - sx
    sdy = dcy - sy
    sdz = dcz - sz
    if arc_det
        sd_xy = sqrt(sdx * sdx + sdy * sdy)
        sv_xy = sqrt(svx * svx + svy * svy)
        if sd_xy <= T(1.0e-12) || sv_xy <= T(1.0e-12)
            return (T(Inf), T(Inf))
        end
        along = (svx * sdx + svy * sdy) / sd_xy
        across = svx * ux + svy * uy
        γ = atan(across, along)
        row = svz * (sd_xy / sv_xy) / pixel_row_mag + row_center
        return (γ / dγ + col_center, row)
    end

    denom = svx * sdx + svy * sdy + svz * sdz
    abs(denom) <= T(1.0e-12) && return (T(Inf), T(Inf))
    t = (sdx * sdx + sdy * sdy + sdz * sdz) / denom
    dpx = sx + t * svx - dcx
    dpy = sy + t * svy - dcy
    dpz = sz + t * svz - dcz
    return (
        (dpx * ux + dpy * uy + dpz * uz) / pixel_mag + col_center,
        (dpx * vx + dpy * vy + dpz * vz) / pixel_row_mag + row_center,
    )
end

# Arc-detector HIR hot path.  Four active z voxels share all transverse
# voxel/view geometry and one walk over the detector rows they cover, while
# retaining an independent accumulator whose update order is
# angle -> column -> row, exactly as in the scalar reference kernel.
# The fixed tile avoids dynamic local arrays (and their GPU address-space
# lowering) on both Metal and CUDA; the final tile is simply predicated.
function _dd_backproject_arc_tile4!(
    volume::AbstractArray{T, 3},
    sinogram::AbstractArray{T, 3},
    geom::CTGeometry,
    bounds::NTuple{3, Float64},
    active_z::UnitRange{Int},
    circular_support::Bool,
    sp,
    dc,
    du,
    dv,
) where {T <: AbstractFloat}
    nx = Int32(size(volume, 1))
    ny = Int32(size(volume, 2))
    nz = Int32(size(volume, 3))
    nc = Int32(size(sinogram, 1))
    nr = Int32(size(sinogram, 2))
    na = Int32(size(sinogram, 3))
    z_first = Int32(first(active_z))
    z_last = Int32(last(active_z))
    active_nz = z_last - z_first + Int32(1)
    ntiles = (active_nz + _DD_BP_Z_TILE - Int32(1)) ÷ _DD_BP_Z_TILE

    vmx = T(-bounds[1] / 2)
    vmy = T(-bounds[2] / 2)
    vmz = T(-bounds[3] / 2)
    vsx = T(bounds[1]) / T(nx)
    vsy = T(bounds[2]) / T(ny)
    vsz = T(bounds[3]) / T(nz)
    mag = T(geom.SDD / geom.SAD)
    ps = T(geom.pixel_size)
    prs = T(geom.pixel_row_size)
    prm = prs * mag
    cc = column_center(T, geom)
    rc = (T(nr) + one(T)) / T(2)
    dγ = T(geom.pixel_size / geom.SAD)
    radius_sq = T(min(bounds[1], bounds[2]) / 2)^2
    columns = _dd_column_table(
        volume,
        nc,
        na,
        sp,
        dc,
        du,
        dv,
        mag,
        ps,
        prm,
        cc,
        dγ,
        vsx,
        vsy,
    )
    # Only the shape is used for iteration.  `ntiles <= active_nz <= nz`.
    tile_domain = view(volume, :, :, Int(z_first):(Int(z_first) + Int(ntiles) - 1))

    let vol = volume,
        sino = sinogram,
        sp = sp,
        dc = dc,
        du = du,
        dv = dv,
        nx = nx,
        ny = ny,
        nc = nc,
        nr = nr,
        na = na,
        z_first = z_first,
        z_last = z_last,
        vmx = vmx,
        vmy = vmy,
        vmz = vmz,
        vsx = vsx,
        vsy = vsy,
        vsz = vsz,
        prm = prm,
        cc = cc,
        rc = rc,
        dγ = dγ,
        circular_support = circular_support,
        radius_sq = radius_sq,
        columns = columns
        _foreachindex(tile_domain) do idx
            idx0 = Int32(idx - 1)
            ix = (idx0 % nx) + Int32(1)
            iy = ((idx0 ÷ nx) % ny) + Int32(1)
            tile = idx0 ÷ (nx * ny)
            iz1 = z_first + tile * Int32(4)
            iz2 = iz1 + Int32(1)
            iz3 = iz1 + Int32(2)
            iz4 = iz1 + Int32(3)
            use2 = iz2 <= z_last
            use3 = iz3 <= z_last
            use4 = iz4 <= z_last

            half = T(0.5)
            xc = fma(T(ix) - half, vsx, vmx)
            yc = fma(T(iy) - half, vsy, vmy)
            if circular_support && xc * xc + yc * yc > radius_sq
                vol[ix, iy, iz1] = zero(T)
                use2 && (vol[ix, iy, iz2] = zero(T))
                use3 && (vol[ix, iy, iz3] = zero(T))
                use4 && (vol[ix, iy, iz4] = zero(T))
                return
            end

            acc1 = zero(T)
            acc2 = zero(T)
            acc3 = zero(T)
            acc4 = zero(T)
            angle = Int32(1)
            while angle <= na
                sx = sp[1, angle]
                sy = sp[2, angle]
                sz = sp[3, angle]
                dcx = dc[1, angle]
                dcy = dc[2, angle]
                dcz = dc[3, angle]
                ux = du[1, angle]
                uy = du[2, angle]
                vz = dv[3, angle]

                # The rows that see the tile's lowest and highest faces, for a voxel at its centre. A tile
                # beyond the detector, by a row and the voxel's own depth, takes nothing from this view.
                sdx = dcx - sx
                sdy = dcy - sy
                sd_xy = sqrt(sdx * sdx + sdy * sdy)
                rho = sqrt((xc - sx) * (xc - sx) + (yc - sy) * (yc - sy))
                zoom = sd_xy / (rho * vz * prm)
                offset = (sz - dcz) / (vz * prm)
                low = (vmz + T(iz1 - Int32(1)) * vsz - sz) * zoom + offset
                high = (vmz + T(min(iz4, z_last)) * vsz - sz) * zoom + offset
                margin = one(T) + T(2) * (vsx + vsy) / rho * max(abs(low), abs(high))
                if max(low, high) + rc < half - margin ||
                        min(low, high) + rc > T(nr) + half + margin
                    angle += Int32(1)
                    continue
                end

                vertical = abs(sy) >= abs(sx)
                s_long = vertical ? sy : sx
                s_tran = vertical ? sx : sy
                it = vertical ? ix : iy
                v_t = vertical ? vsx : vsy
                vmin_t = vertical ? vmx : vmy
                lp = vertical ? yc : xc
                mf = s_long / (s_long - lp)
                t0 = _dd_edge(s_tran, vmin_t, T(it - Int32(1)), v_t, mf)
                t1 = _dd_edge(s_tran, vmin_t, T(it), v_t, mf)
                tvlo = min(t0, t1)
                tvhi = max(t0, t1)

                # The detector columns whose footprint meets [tvlo, tvhi]: a point t of the iso-plane is
                # seen at the fan angle atan(across, along), which turns by at most dt / |s_long|. (The
                # 0.05 of a column or row is for rounding: a column or row that does not meet the
                # voxel adds nothing.)
                t_mid = half * (tvlo + tvhi)
                svx = vertical ? t_mid - sx : -sx
                svy = vertical ? -sy : t_mid - sy
                c_mid = atan(svx * ux + svy * uy, (svx * sdx + svy * sdy) / sd_xy) / dγ + cc
                reach = half * (tvhi - tvlo) / (abs(s_long) * dγ) + half + T(0.05)
                col = max(Int32(1), unsafe_trunc(Int32, ceil(c_mid - reach)))
                c1 = min(nc, unsafe_trunc(Int32, floor(c_mid + reach)))

                # The five z faces of the four lanes on the iso-plane
                z0 = _dd_edge(sz, vmz, T(iz1 - Int32(1)), vsz, mf)
                z1 = _dd_edge(sz, vmz, T(iz1), vsz, mf)
                z2 = _dd_edge(sz, vmz, T(iz2), vsz, mf)
                z3 = _dd_edge(sz, vmz, T(iz3), vsz, mf)
                z4 = _dd_edge(sz, vmz, T(iz4), vsz, mf)
                z_end = use4 ? z4 : use3 ? z3 : use2 ? z2 : z1

                while col <= c1
                    ox = _dd_overlap(
                        columns[1, col, angle],
                        columns[2, col, angle],
                        tvlo,
                        tvhi,
                    )
                    if ox > zero(T)
                        scale_col = columns[3, col, angle]
                        c4 = columns[4, col, angle]
                        coefficient = columns[5, col, angle] * ox
                        # the rows' edges on the iso-plane: `base + (row ± 1/2 − rc)·step`
                        step = scale_col * prm * vz
                        base = fma(scale_col, dcz - sz, sz)
                        inv_step = one(T) / step
                        ra = (z0 - base) * inv_step + rc
                        rb = (z_end - base) * inv_step + rc
                        row = max(
                            Int32(1),
                            unsafe_trunc(Int32, ceil(min(ra, rb) - half - T(0.05))),
                        )
                        r1 = min(
                            nr,
                            unsafe_trunc(Int32, floor(max(ra, rb) + half + T(0.05))),
                        )
                        while row <= r1
                            ea = fma(T(row) - half - rc, step, base)
                            eb = fma(T(row) + half - rc, step, base)
                            lo = min(ea, eb)
                            hi = max(ea, eb)
                            height = half * (ea + eb) - sz
                            signal = sino[col, row, angle] *
                                coefficient *
                                sqrt(fma(height, height, c4))
                            # (a lane past `z_last` is not stored)
                            acc1 = fma(signal, _dd_overlap(lo, hi, z0, z1), acc1)
                            acc2 = fma(signal, _dd_overlap(lo, hi, z1, z2), acc2)
                            acc3 = fma(signal, _dd_overlap(lo, hi, z2, z3), acc3)
                            acc4 = fma(signal, _dd_overlap(lo, hi, z3, z4), acc4)
                            row += Int32(1)
                        end
                    end
                    col += Int32(1)
                end
                angle += Int32(1)
            end
            vol[ix, iy, iz1] = acc1
            use2 && (vol[ix, iy, iz2] = acc2)
            use3 && (vol[ix, iy, iz3] = acc3)
            use4 && (vol[ix, iy, iz4] = acc4)
        end
    end
    return volume
end

"""
    dd_backproject!(volume, sinogram, geom; volume_extent=nothing, ...)

Apply the exact algebraic transpose of [`dd_forward_project!`](@ref). Each
voxel gathers the detector cells overlapped by its projected footprint and
reuses `_dd_cell_setup` plus the identical `ox * oz * norm` coefficient from
the forward operator. The gather formulation is deterministic and needs no
floating-point atomics on GPU backends.
"""
function dd_backproject!(
    volume::AbstractArray{T, 3},
    sinogram::AbstractArray{T, 3},
    geom::CTGeometry;
    volume_extent::Union{Nothing, NTuple{3, Float64}} = nothing,
    active_z::Union{Nothing, UnitRange{Int}} = nothing,
    circular_support::Bool = false,
    ws_source_positions = nothing,
    ws_detector_centers = nothing,
    ws_detector_u = nothing,
    ws_detector_v = nothing,
) where {T <: AbstractFloat}
    nx = Int32(size(volume, 1))
    ny = Int32(size(volume, 2))
    nz = Int32(size(volume, 3))
    nc = Int32(size(sinogram, 1))
    nr = Int32(size(sinogram, 2))
    na = Int32(size(sinogram, 3))

    if active_z !== nothing &&
            (isempty(active_z) || first(active_z) < 1 || last(active_z) > nz)
        throw(ArgumentError(
            "active_z must be a nonempty unit range within 1:$(nz), got $(active_z)",
        ))
    end

    bounds = volume_extent === nothing ? geom.fov : volume_extent
    vmx = T(-bounds[1] / 2)
    vmy = T(-bounds[2] / 2)
    vmz = T(-bounds[3] / 2)
    vsx = T(bounds[1]) / T(nx)
    vsy = T(bounds[2]) / T(ny)
    vsz = T(bounds[3]) / T(nz)
    _dd_check_isotropy(vsx, vsy)

    mag = T(geom.SDD / geom.SAD)
    ps = T(geom.pixel_size)
    prs = T(geom.pixel_row_size)
    pm = ps * mag
    prm = prs * mag
    cc = column_center(T, geom)
    rc = (T(nr) + one(T)) / T(2)
    arc_det = is_arc(geom)
    dγ = T(geom.pixel_size / geom.SAD)
    z_first = active_z === nothing ? Int32(1) : Int32(first(active_z))
    z_last = active_z === nothing ? nz : Int32(last(active_z))
    active_volume = view(volume, :, :, Int(z_first):Int(z_last))
    radius_sq = T(min(bounds[1], bounds[2]) / 2)^2

    sp = _dd_geom_array(ws_source_positions, volume, geom.source_positions, T)
    dc = _dd_geom_array(ws_detector_centers, volume, geom.detector_centers, T)
    du = _dd_geom_array(ws_detector_u, volume, geom.detector_u, T)
    dv = _dd_geom_array(ws_detector_v, volume, geom.detector_v, T)

    if arc_det && active_z !== nothing
        return _dd_backproject_arc_tile4!(
            volume,
            sinogram,
            geom,
            bounds,
            active_z,
            circular_support,
            sp,
            dc,
            du,
            dv,
        )
    end

    let sino = sinogram,
        sp = sp,
        dc = dc,
        du = du,
        dv = dv,
        nx = nx,
        ny = ny,
        nc = nc,
        nr = nr,
        na = na,
        vmx = vmx,
        vmy = vmy,
        vmz = vmz,
        vsx = vsx,
        vsy = vsy,
        vsz = vsz,
        mag = mag,
        ps = ps,
        prs = prs,
        pm = pm,
        prm = prm,
        cc = cc,
        rc = rc,
        arc_det = arc_det,
        dγ = dγ,
        z_first = z_first,
        circular_support = circular_support,
        radius_sq = radius_sq
        _foreachindex(active_volume) do idx
            idx0 = Int32(idx - 1)
            ix = (idx0 % nx) + Int32(1)
            iy = ((idx0 ÷ nx) % ny) + Int32(1)
            iz = (idx0 ÷ (nx * ny)) + z_first
            xc = fma(T(ix) - T(0.5), vsx, vmx)
            yc = fma(T(iy) - T(0.5), vsy, vmy)
            if circular_support && xc * xc + yc * yc > radius_sq
                active_volume[idx] = zero(T)
                return
            end
            zc = fma(T(iz) - T(0.5), vsz, vmz)
            half = T(0.5)
            acc = zero(T)

            angle = Int32(1)
            while angle <= na
                sx = sp[1, angle]
                sy = sp[2, angle]
                sz = sp[3, angle]
                dcx = dc[1, angle]
                dcy = dc[2, angle]
                dcz = dc[3, angle]
                ux = du[1, angle]
                uy = du[2, angle]
                uz = du[3, angle]
                vx = dv[1, angle]
                vy = dv[2, angle]
                vz = dv[3, angle]

                # Voxel/view geometry is independent of the candidate detector
                # cell.  Hoist it out of the hot col×row loop; `_dd_cell_setup`
                # returns the same values but historically caused these divides
                # and projected voxel-boundary calculations to be repeated for
                # every candidate cell.
                vertical_v = abs(sy) >= abs(sx)
                s_long_v = vertical_v ? sy : sx
                s_tran_v = vertical_v ? sx : sy
                il_v = vertical_v ? iy : ix
                it_v = vertical_v ? ix : iy
                v_long_v = vertical_v ? vsy : vsx
                vmin_long_v = vertical_v ? vmy : vmx
                v_t_v = vertical_v ? vsx : vsy
                vmin_t_v = vertical_v ? vmx : vmy
                lp_v = fma(T(il_v) - half, v_long_v, vmin_long_v)
                mf_v = s_long_v / (s_long_v - lp_v)
                t0_v = _dd_edge(s_tran_v, vmin_t_v, T(it_v - Int32(1)), v_t_v, mf_v)
                t1_v = _dd_edge(s_tran_v, vmin_t_v, T(it_v), v_t_v, mf_v)
                z0_v = _dd_edge(sz, vmz, T(iz - Int32(1)), vsz, mf_v)
                z1_v = _dd_edge(sz, vmz, T(iz), vsz, mf_v)

                cmin = T(Inf)
                cmax = T(-Inf)
                rmin = T(Inf)
                rmax = T(-Inf)
                if arc_det
                    sdx = dcx - sx
                    sdy = dcy - sy
                    sd_xy = sqrt(sdx * sdx + sdy * sdy)
                    # Fan-angle extrema occur at the four transverse corners.
                    bx = Int32(-1)
                    while bx <= Int32(1)
                        by = Int32(-1)
                        while by <= Int32(1)
                            svx = xc + T(bx) * half * vsx - sx
                            svy = yc + T(by) * half * vsy - sy
                            along = (svx * sdx + svy * sdy) / sd_xy
                            across = svx * ux + svy * uy
                            c = atan(across, along) / dγ + cc
                            cmin = min(cmin, c)
                            cmax = max(cmax, c)
                            by += Int32(2)
                        end
                        bx += Int32(2)
                    end

                    # Axial cylindrical projection depends on 1/rho. The
                    # closest xy point can lie on a box face, so corner-only
                    # bounds are not conservative here.
                    x0 = xc - half * vsx
                    x1 = xc + half * vsx
                    y0 = yc - half * vsy
                    y1 = yc + half * vsy
                    qx = sx - clamp(sx, x0, x1)
                    qy = sy - clamp(sy, y0, y1)
                    rho_min = sqrt(qx * qx + qy * qy)
                    rho_max_sq = zero(T)
                    bx = Int32(-1)
                    while bx <= Int32(1)
                        by = Int32(-1)
                        while by <= Int32(1)
                            qxc = xc + T(bx) * half * vsx - sx
                            qyc = yc + T(by) * half * vsy - sy
                            rho_max_sq = max(rho_max_sq, qxc * qxc + qyc * qyc)
                            by += Int32(2)
                        end
                        bx += Int32(2)
                    end
                    rho_min = max(rho_min, T(1.0e-12))
                    rho_max = sqrt(rho_max_sq)
                    bz = Int32(-1)
                    while bz <= Int32(1)
                        zeta = zc + T(bz) * half * vsz - sz
                        ra = (sz + sd_xy * zeta / rho_min - dcz) / prm + rc
                        rb = (sz + sd_xy * zeta / rho_max - dcz) / prm + rc
                        rmin = min(rmin, ra, rb)
                        rmax = max(rmax, ra, rb)
                        bz += Int32(2)
                    end
                else
                    # Planar detector coordinates are linear-fractional over
                    # the voxel box; with the source outside the box their
                    # extrema occur at the eight corners.
                    bx = Int32(-1)
                    while bx <= Int32(1)
                        by = Int32(-1)
                        while by <= Int32(1)
                            bz = Int32(-1)
                            while bz <= Int32(1)
                                c, r = _dd_project_point(
                                    xc + T(bx) * half * vsx,
                                    yc + T(by) * half * vsy,
                                    zc + T(bz) * half * vsz,
                                    sx,
                                    sy,
                                    sz,
                                    dcx,
                                    dcy,
                                    dcz,
                                    ux,
                                    uy,
                                    uz,
                                    vx,
                                    vy,
                                    vz,
                                    pm,
                                    prm,
                                    cc,
                                    rc,
                                    false,
                                    dγ,
                                )
                                cmin = min(cmin, c)
                                cmax = max(cmax, c)
                                rmin = min(rmin, r)
                                rmax = max(rmax, r)
                                bz += Int32(2)
                            end
                            by += Int32(2)
                        end
                        bx += Int32(2)
                    end
                end

                # A detector cell centred at `i` overlaps the projected voxel
                # interval iff [i-1/2, i+1/2] intersects [min,max].  The
                # conservative point bounds above give the mathematical
                # integer limits. Retain one outward safety cell because the
                # arc row envelope and DD's column-averaged scale are evaluated
                # through different floating-point expressions; exact overlap
                # tests below discard every nonintersecting safety candidate.
                c0 = max(Int32(1), unsafe_trunc(Int32, ceil(cmin - half)) - Int32(1))
                c1 = min(nc, unsafe_trunc(Int32, floor(cmax + half)) + Int32(1))
                r0 = max(Int32(1), unsafe_trunc(Int32, ceil(rmin - half)) - Int32(1))
                r1 = min(nr, unsafe_trunc(Int32, floor(rmax + half)) + Int32(1))

                col = c0
                while col <= c1
                    valid_x,
                        _,
                        s_long_c,
                        _,
                        dXlo,
                        dXhi,
                        detXstep,
                        deltaT,
                        scale_col,
                        _,
                        _,
                        _,
                        _,
                        v_long_c,
                        _ = _dd_col_setup(
                        col,
                        sx,
                        sy,
                        sz,
                        dcx,
                        dcy,
                        ux,
                        uy,
                        mag,
                        ps,
                        cc,
                        nx,
                        ny,
                        vmx,
                        vmy,
                        vsx,
                        vsy,
                        arc_det,
                        dγ,
                    )
                    if valid_x
                        ox = _dd_overlap(dXlo, dXhi, min(t0_v, t1_v), max(t0_v, t1_v))
                        if ox > zero(T)
                            row = r0
                            while row <= r1
                                valid_z, dZlo, dZhi, norm = _dd_row_setup(
                                    row,
                                    sz,
                                    dcz,
                                    vz,
                                    mag,
                                    prs,
                                    rc,
                                    scale_col,
                                    s_long_c,
                                    deltaT,
                                    v_long_c,
                                    detXstep,
                                )
                                if valid_z
                                    oz = _dd_overlap(
                                        dZlo,
                                        dZhi,
                                        min(z0_v, z1_v),
                                        max(z0_v, z1_v),
                                    )
                                    if oz > zero(T)
                                        acc = fma(
                                            sino[col, row, angle] * ox * oz,
                                            norm,
                                            acc,
                                        )
                                    end
                                end
                                row += Int32(1)
                            end
                        end
                    end
                    col += Int32(1)
                end
                angle += Int32(1)
            end
            active_volume[idx] = acc
        end
    end
    return volume
end
