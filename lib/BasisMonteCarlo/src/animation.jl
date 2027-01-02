# =============================================================================
# Animations of recorded photons
# =============================================================================
# A movie is one SVG picture whose parts appear and move on a clock that starts again at the end. It
# needs no video file and no program in the page: a browser plays it, any size is sharp, and the
# text stays text. Every path in the movies below is a path Geant4 took (`record_tracks`). Three
# things are drawn and not simulated, and the captions say so: the light in a scintillator, the
# spread of a charge cloud, and how fast a photon moves.
#
# A reader who asked the system for less motion sees the last frame, and a click pauses the movie.
# =============================================================================

"The colors of the notebooks' figures."
const MOVIE_COLORS = (
    photon = "#215ca8",
    xray = "#e6730d",
    electron = "#b31f2b",
    kept = "#458c57",
    light = "#f2b705",
    crystal = "#e8ebf2",
    edge = "#4d5c70",
    gap = "#d9d4b3",
    metal = "#40404d",
    ink = "#212129",
    muted = "#6b6b75",
    patient = "#dbe6f3",
)

"""
    Movie(width, height; seconds, description)

A looping animation on a canvas of `width × height`, as SVG; `description` is read aloud where the
picture cannot be seen. Parts are added with the functions of this file. In Pluto and on a web page it
plays by itself.
"""
struct Movie
    width::Int
    height::Int
    seconds::Base.RefValue{Float64}
    description::String
    parts::Vector{Any} # strings, or functions of the length in seconds
end

Movie(width, height; seconds = 1.0, description) = Movie(
    width,
    height,
    Ref(Float64(seconds)),
    description,
    Any[],
)

_n(x) = (r = round(x; digits = 2); isinteger(r) ? string(Int(r)) : string(r))
_escape(s) = replace(
    string(s),
    "&" => "&amp;",
    "<" => "&lt;",
    ">" => "&gt;",
    "\"" => "&quot;",
)

# An attribute that takes `values` at `times` (s), linear in between, or in steps
function _animate(attribute, times, values, seconds; steps = false)
    t, v = collect(Float64, times), collect(Any, values)
    first(t) > 0 && (pushfirst!(t, 0.0); pushfirst!(v, first(v)))
    steps || last(t) >= seconds || (push!(t, seconds); push!(v, last(v)))
    key(x) = string(round(clamp(x / seconds, 0, 1); digits = 5))
    return string(
        "<animate attributeName=\"",
        attribute,
        "\" dur=\"",
        _n(seconds),
        "s\" ",
        "repeatCount=\"indefinite\" calcMode=\"",
        steps ? "discrete" : "linear",
        "\" ",
        "keyTimes=\"",
        join(key.(t), ";"),
        "\" values=\"",
        join(v, ";"),
        "\"/>",
    )
end

# seen from `from` to `until` (nothing: to the end)
function _visible(from, until, seconds)
    times, values = until === nothing ?
        ([0.0, from], [0, 1]) :
        ([0.0, from, until], [0, 1, 0])
    from <= 0 && (popfirst!(times); popfirst!(values); times[1] = 0.0)
    return _animate("opacity", times, values, seconds; steps = true)
end

"A rectangle; with `from` and `until` (s) it is there only for that time."
function rect!(
    m::Movie,
    x,
    y,
    w,
    h;
    fill = "none",
    stroke = "none",
    width = 1.5,
    radius = 0,
    opacity = 1,
    from = 0,
    until = nothing,
)
    shape = string(
        "<rect x=\"",
        _n(x),
        "\" y=\"",
        _n(y),
        "\" width=\"",
        _n(w),
        "\" height=\"",
        _n(h),
        "\" rx=\"",
        radius,
        "\" fill=\"",
        fill,
        "\" stroke=\"",
        stroke,
        "\" stroke-width=\"",
        width,
        "\" fill-opacity=\"",
        opacity,
        "\"",
    )
    return _timed!(m, shape, "</rect>", from, until)
end

"An ellipse, timed as a rectangle is."
function ellipse!(
    m::Movie,
    x,
    y,
    rx,
    ry = rx;
    fill = "none",
    stroke = "none",
    width = 1.5,
    opacity = 1,
    from = 0,
    until = nothing,
)
    shape = string(
        "<ellipse cx=\"",
        _n(x),
        "\" cy=\"",
        _n(y),
        "\" rx=\"",
        _n(rx),
        "\" ry=\"",
        _n(ry),
        "\" fill=\"",
        fill,
        "\" stroke=\"",
        stroke,
        "\" stroke-width=\"",
        width,
        "\" fill-opacity=\"",
        opacity,
        "\"",
    )
    return _timed!(m, shape, "</ellipse>", from, until)
end

"A line of text, timed as a rectangle is."
function text!(
    m::Movie,
    x,
    y,
    words;
    size = 22,
    color = MOVIE_COLORS.ink,
    anchor = "start",
    bold = false,
    from = 0,
    until = nothing,
)
    shape = string(
        "<text x=\"",
        _n(x),
        "\" y=\"",
        _n(y),
        "\" font-size=\"",
        size,
        "\" fill=\"",
        color,
        "\" text-anchor=\"",
        anchor,
        "\"",
        bold ? " font-weight=\"700\"" : "",
    )
    return _timed!(m, shape, _escape(words) * "</text>", from, until)
end

function _timed!(m::Movie, shape, close, from, until)
    if from <= 0 && until === nothing
        push!(m.parts, string(shape, ">", close))
    else
        # the last frame, for a reader without motion, keeps what stays to the end
        class = until === nothing ? "mc-late" : "mc-gone"
        push!(
            m.parts,
            T -> string(
                shape,
                " class=\"",
                class,
                "\" opacity=\"0\">",
                _visible(from, until, T),
                close,
            ),
        )
    end
    return m
end

"A still line through `points`, timed as a rectangle is."
function line!(
    m::Movie,
    points;
    color = MOVIE_COLORS.ink,
    width = 2,
    dash = "",
    opacity = 1,
    fill = "none",
    from = 0,
    until = nothing,
)
    shape = string(
        "<polyline points=\"",
        join((string(_n(p[1]), ",", _n(p[2])) for p in points), " "),
        "\" fill=\"",
        fill,
        "\" stroke=\"",
        color,
        "\" stroke-width=\"",
        width,
        "\" stroke-opacity=\"",
        opacity,
        "\" stroke-linejoin=\"round\" stroke-linecap=\"round\"",
        isempty(dash) ? "" : " stroke-dasharray=\"$(dash)\"",
    )
    return _timed!(m, shape, "</polyline>", from, until)
end

"""
    trail!(movie, points, times; color, width, until = nothing, fade = 1)

A particle's path through `points`, drawn as the particle passes each at `times` (s), with a dot at its
head. After `until` the path stays at the opacity `fade`.
"""
function trail!(
    m::Movie,
    points,
    times;
    color = MOVIE_COLORS.photon,
    width = 3,
    head = 5,
    until = nothing,
    fade = 0.25,
)
    lengths = [0.0; cumsum(hypot.(diff(first.(points)), diff(last.(points))))]
    total = last(lengths)
    total > 0.5 || return m
    d = "M" * join((string(_n(p[1]), " ", _n(p[2])) for p in points), "L")
    push!(
        m.parts,
        T -> string(
            "<path class=\"mc-trail\" d=\"",
            d,
            "\" fill=\"none\" stroke=\"",
            color,
            "\" stroke-width=\"",
            width,
            "\" stroke-linecap=\"butt\" stroke-linejoin=\"round\" stroke-dasharray=\"",
            _n(total),
            " ",
            _n(total + 20),
            "\" stroke-dashoffset=\"",
            _n(total),
            "\">",
            _animate("stroke-dashoffset", times, _n.(total .- lengths), T),
            until === nothing ?
                "" :
                _animate("opacity", [0.0, until], [1, fade], T; steps = true),
            "</path>",
        ),
    )
    head > 0 &&
        push!(
            m.parts,
            T -> string(
                "<circle class=\"mc-gone\" r=\"",
                head,
                "\" fill=\"",
                color,
                "\" opacity=\"0\">",
                _animate("cx", times, _n.(first.(points)), T),
                _animate("cy", times, _n.(last.(points)), T),
                _visible(first(times), last(times), T),
                "</circle>",
            ),
        )
    return m
end

"Something that moves from `a` to `b` between two times while its radius goes from `r[1]` to `r[2]`."
function drift!(
    m::Movie,
    a,
    b,
    from,
    until;
    r = (4, 10),
    color = MOVIE_COLORS.photon,
    opacity = 0.5,
)
    push!(
        m.parts,
        T -> string(
            "<circle class=\"mc-gone\" fill=\"",
            color,
            "\" fill-opacity=\"",
            opacity,
            "\" opacity=\"0\">",
            _animate("cx", (from, until), _n.((a[1], b[1])), T),
            _animate("cy", (from, until), _n.((a[2], b[2])), T),
            _animate("r", (from, until), _n.(r), T),
            _visible(from, until, T),
            "</circle>",
        ),
    )
    return m
end

"""
A bar standing on `base` whose height (px) goes to each of `heights` at `times`, in `rise` seconds.
"""
function bar!(m::Movie, x, base, w, times, heights; color = MOVIE_COLORS.kept, rise = 0.25)
    t, h = [0.0], [0.0]
    for (time, height) in zip(times, heights)
        append!(t, (max(time, last(t)), max(time, last(t)) + rise))
        append!(h, (last(h), height))
    end
    push!(
        m.parts,
        T -> string(
            "<rect x=\"",
            _n(x),
            "\" width=\"",
            _n(w),
            "\" fill=\"",
            color,
            "\" y=\"",
            _n(base - last(h)),
            "\" height=\"",
            _n(last(h)),
            "\">",
            _animate("y", t, _n.(base .- h), T),
            _animate("height", t, _n.(h), T),
            "</rect>",
        ),
    )
    return m
end

"A number that changes: `words[k]` from `times[k]` on, `start` before."
function counter!(m::Movie, x, y, times, words; start = "0", kw...)
    all_times, all_words = [0.0; times], [start; words]
    for k in eachindex(all_times)
        until = k < length(all_times) ? all_times[k + 1] : nothing
        until !== nothing && until <= all_times[k] && continue
        text!(m, x, y, all_words[k]; from = all_times[k], until, kw...)
    end
    return m
end

function Base.show(io::IO, ::MIME"image/svg+xml", m::Movie)
    T = m.seconds[]
    print(
        io,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 ",
        m.width,
        " ",
        m.height,
        "\" role=\"img\" aria-label=\"",
        _escape(m.description),
        "\" style=\"width:100%;height:auto;",
        "display:block;background:#fff;border-radius:12px;cursor:pointer\" ",
        "font-family=\"'TeX Gyre Heros',Helvetica,Arial,sans-serif\" ",
        "onclick=\"this.animationsPaused()?this.unpauseAnimations():this.pauseAnimations()\">",
        "<title>",
        _escape(m.description),
        " Click to pause.</title>",
        "<style>@media (prefers-reduced-motion:reduce){.mc-trail{stroke-dashoffset:0!important}",
        ".mc-late{opacity:1!important}.mc-gone{display:none}}</style>",
    )
    for part in m.parts
        print(io, part isa AbstractString ? part : part(T))
    end
    return print(io, "</svg>")
end

Base.show(io::IO, ::MIME"text/html", m::Movie) = show(io, MIME("image/svg+xml"), m)

# -----------------------------------------------------------------------------
# A recorded photon on the movie's clock
# -----------------------------------------------------------------------------

_photon(p::Symbol) = p === :primary || p === :fluorescence || p === :bremsstrahlung

"""
    photon_story(record, event; start, speed) -> (paths, stops, finish)

One photon of a [`TrackRecord`](@ref) and every photon it makes, on a clock: the photon enters at
`start` (s) and every photon covers `speed` mm per second. `paths` are the photons' paths
(`particle`, `points` in mm, `times`), `stops` the places where one of them left energy (`point`,
`time`, `process`, `energy_keV`: what it left within reach of an electron).
"""
function photon_story(
    record::TrackRecord,
    event::Integer;
    start::Real = 0.0,
    speed::Real = 1.0,
)
    steps = filter(s -> s.event == event, record.steps)
    tracks = unique(s.track for s in steps)
    born = Dict{Int, Float64}()
    paths, stops = NamedTuple[], NamedTuple[]
    apart(a, b) = sqrt(sum(abs2, a .- b))
    for id in sort(tracks)
        # (Geant4 numbers a parent before its children)
        own = filter(s -> s.track == id, steps)
        parent = first(own).parent
        here = first(own).start
        t = if haskey(born, id)
            born[id]
        else
            # when its parent was where it starts
            path = findlast(p -> p.track == parent, paths)
            path === nothing ?
                get(born, parent, Float64(start)) :
                paths[path].times[argmin([apart(p, here) for p in paths[path].points])]
        end
        born[id] = t
        _photon(first(own).particle) || continue
        points, times = [here], [t]
        for s in own
            t += apart(s.start, s.stop) / speed
            push!(points, s.stop)
            push!(times, t)
            s.process in ("phot", "compt", "Rayl") &&
                push!(
                    stops,
                    (point = s.stop, time = t, process = s.process, energy_keV = Ref(0.0)),
                )
        end
        push!(paths, (; track = id, particle = first(own).particle, points, times))
    end
    for s in steps
        s.edep_keV > 0 && !isempty(stops) || continue
        where_ = _photon(s.particle) ? s.stop : s.start
        stops[argmin([apart(p.point, where_) for p in stops])].energy_keV[] += s.edep_keV
    end
    finish = maximum(p -> last(p.times), paths; init = Float64(start))
    return (; paths, stops = [
        merge(s, (energy_keV = s.energy_keV[],))
        for s in stops
    ], finish)
end

# the part of a path inside a box of the canvas, with its times
function _clip_path(points, times, box)
    x0, y0, x1, y1 = box
    inside(p) = x0 <= p[1] <= x1 && y0 <= p[2] <= y1
    out_points, out_times = NTuple{2, Float64}[], Float64[]
    for k in 1:(length(points) - 1)
        a, b = points[k], points[k + 1]
        # Liang–Barsky: the span of the step inside the box
        lo, hi = 0.0, 1.0
        for (p, d, low, high) in ((a[1], b[1] - a[1], x0, x1), (a[2], b[2] - a[2], y0, y1))
            if d == 0
                low <= p <= high || (hi = -1.0)
            else
                s, e = minmax((low - p) / d, (high - p) / d)
                lo, hi = max(lo, s), min(hi, e)
            end
        end
        hi > lo || continue
        at(s) = (a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2]))
        when(s) = times[k] + s * (times[k + 1] - times[k])
        isempty(out_points) && (push!(out_points, at(lo)); push!(out_times, when(lo)))
        push!(out_points, at(hi))
        push!(out_times, when(hi))
        inside(b) || break
    end
    return out_points, out_times
end

_photon_color(particle) = particle === :primary ? MOVIE_COLORS.photon : MOVIE_COLORS.xray

function _draw_story!(m::Movie, story, project, box; width = 3, until = nothing, fade = 0.3)
    for path in story.paths
        points, times = _clip_path(map(project, path.points), path.times, box)
        length(points) > 1 &&
            trail!(
                m,
                points,
                times;
                color = _photon_color(path.particle),
                width,
                until,
                fade,
            )
    end
    return m
end

# a legend: pairs of color and words in a row
function _legend!(m::Movie, x, y, entries; size = 20, gap = 36)
    for (color, words, shape) in entries
        shape === :dot ?
            ellipse!(m, x + 12, y - 7, 7; fill = color) :
            shape === :box ?
                rect!(m, x, y - 16, 20, 18; fill = color) :
                line!(m, ((x, y - 7), (x + 28, y - 7)); color, width = 5)
        x += 38
        text!(m, x, y, words; size, color = MOVIE_COLORS.muted)
        x += 0.53 * size * length(words) + gap
    end
    return m
end

# -----------------------------------------------------------------------------
# Slabs: what each photon leaves behind
# -----------------------------------------------------------------------------

"""
    slab_movie(records; labels, photons = 30, bin_keV = 3, interval = 0.5) -> Movie

Photons of a [`TrackRecord`](@ref) enter a slab one after the other, and the energy each leaves there
falls as a box onto a histogram. With a vector of records, one panel per slab.
"""
slab_movie(record::TrackRecord; label = "", kw...) = slab_movie(
    [record];
    labels = [label],
    kw...,
)

function slab_movie(
    records::AbstractVector{TrackRecord};
    labels,
    photons::Integer = 30,
    bin_keV::Real = 3,
    interval::Real = 0.5,
)
    E = first(records).energy_keV
    wide = length(records) == 1
    column = wide ? 1200 : 1200 ÷ length(records)
    m = Movie(
        1200,
        wide ? 560 : 810;
        description = "Photons of $(round(Int, E)) keV enter $(join(labels, ", ")) one by one; the energy each leaves is added to a histogram.",
    )
    finish = 0.0
    for (k, (record, label)) in enumerate(zip(records, labels))
        depth = record.detector.thickness_mm
        left = (k - 1) * column
        # the slab: in a single panel the beam comes from the left, in several from above
        box, slab, project, scale = if wide
            scale = 300 / depth
            (left + 20, 90, left + 600, 450),
                (left + 150, 90, 300, 360),
                p -> (left + 150 + p[3] * scale, 270 + p[1] * scale), scale
        else
            scale = 190 / depth
            (left + 16, 80, left + column - 16, 370),
                (left + 16, 140, column - 32, 190),
                p -> (left + column / 2 + p[1] * scale, 140 + p[3] * scale), scale
        end
        rect!(m, slab...; fill = MOVIE_COLORS.crystal, stroke = MOVIE_COLORS.edge)
        text!(
            m,
            wide ? left + 300 : left + column / 2,
            52,
            label;
            size = 24,
            bold = true,
            anchor = "middle",
        )
        text!(
            m,
            wide ? left + 300 : left + column - 24,
            wide ? 482 : 322,
            string(round(depth; sigdigits = 2), " mm");
            size = 19,
            color = MOVIE_COLORS.muted,
            anchor = wide ? "middle" : "end",
        )
        # the histogram of what each photon leaves
        x0, base = wide ? (left + 680, 450) : (left + 30, 690)
        w = wide ? 480 : column - 56
        bins = ceil(Int, (E + 1) / bin_keV)
        bw = w / bins
        tally = zeros(Int, bins)
        events = 1:min(photons, length(record.edep_keV))
        bin(e) = clamp(floor(Int, e / bin_keV) + 1, 1, bins)
        highest = maximum(count(j -> bin(record.edep_keV[j]) == b, events) for b in 1:bins)
        bh = min(bw, (wide ? 330 : 270) / highest)
        line!(m, ((x0, base), (x0 + w, base)); color = MOVIE_COLORS.edge)
        for tick in 0:20:floor(Int, E)
            text!(
                m,
                x0 + tick / bin_keV * bw,
                base + 26,
                tick;
                size = 19,
                color = MOVIE_COLORS.muted,
                anchor = "middle",
            )
        end
        text!(
            m,
            x0 + w / 2,
            base + 54,
            wide ? "Energy a Photon Leaves in the Crystal (keV)" : "Energy Left (keV)";
            size = 20,
            anchor = "middle",
        )
        wide &&
            text!(
                m,
                x0 + w / 2,
                52,
                "One Box per Photon";
                size = 24,
                bold = true,
                anchor = "middle",
            )
        for (j, event) in enumerate(events)
            story = photon_story(
                record,
                event;
                start = 0.3 + (j - 1) * interval - 10 * scale / 420,
                speed = 420 / scale,
            )
            # (the beam starts 10 mm before the slab: the clock above puts its arrival on time)
            t_end = 0.3 + (j - 1) * interval + 1.4
            _draw_story!(m, story, project, box; width = 2.5, until = t_end, fade = 0.35)
            last_stop = 0.3 + (j - 1) * interval
            for s in story.stops
                s.process == "phot" && s.energy_keV > 5 || continue
                x, y = project(s.point)
                ellipse!(m, x, y, 4.5; fill = MOVIE_COLORS.electron, from = s.time)
                last_stop = max(last_stop, s.time)
            end
            energy = record.edep_keV[event]
            b = bin(energy)
            tally[b] += 1
            top = base - tally[b] * bh
            t = last_stop + 0.15
            x = x0 + (b - 0.5) * bw
            drift!(
                m,
                (x, wide ? 90 : 400),
                (x, top + bh / 2),
                t,
                t + 0.35;
                r = (4, 4),
                color = MOVIE_COLORS.kept,
                opacity = 1,
            )
            rect!(
                m,
                x0 + (b - 1) * bw + 0.75,
                top + 0.75,
                bw - 1.5,
                bh - 1.5;
                fill = MOVIE_COLORS.kept,
                from = t + 0.35,
            )
            finish = max(finish, t + 0.35)
        end
    end
    _legend!(
        m,
        24,
        m.height - 18,
        (
            (MOVIE_COLORS.photon, "Photon", :line),
            (MOVIE_COLORS.xray, "Characteristic X Ray", :line),
            (MOVIE_COLORS.electron, "Absorbed", :dot),
            (MOVIE_COLORS.kept, "One Photon's Energy", :box),
        ),
    )
    m.seconds[] = finish + 3
    return m
end

# -----------------------------------------------------------------------------
# Dexels: from a photon to a signal
# -----------------------------------------------------------------------------

# One photon of each outcome, then the earliest others, in the order they were fired
function _showcase(record, dexel_of, depth, n)
    outcome(e) = begin
        story = photon_story(record, e)
        xrays = filter(p -> p.particle !== :primary, story.paths)
        kept = Dict{Any, Float64}()
        for s in story.stops
            d = dexel_of(s.point)
            kept[d] = get(kept, d, 0.0) + s.energy_keV
        end
        home = dexel_of((0.0, 0.0, depth / 2))
        isempty(story.stops) && return :through
        any(d !== nothing && d != home && k > 5 for (d, k) in kept) && return :neighbor
        get(kept, nothing, 0.0) > 5 && return :elsewhere
        any(last(p.points)[3] < 0 for p in xrays) && return :front
        any(s.process == "compt" for s in story.stops) && return :compton
        return :absorbed
    end
    events = eachindex(record.edep_keV)
    outcomes = [outcome(e) for e in events]
    chosen = Int[]
    for (o, want) in (
            (:absorbed, 2),
            (:neighbor, 2),
            (:front, 1),
            (:through, 1),
            (:compton, 1),
        )
        append!(chosen, first(findall(==(o), outcomes), want))
    end
    for e in events
        length(chosen) >= n && break
        e in chosen || outcomes[e] === :elsewhere || push!(chosen, e)
    end
    # a photon kept whole first, then mixed as they were fired
    sort!(chosen)
    k = findfirst(e -> outcomes[e] === :absorbed, chosen)
    k === nothing || pushfirst!(chosen, popat!(chosen, k))
    return chosen
end

"""
    dexel_movie(record; pitch_mm, septum_mm = 0, thresholds_keV = nothing, material, dexels = 3,
                photons = 8) -> Movie

What a few photons of a [`TrackRecord`](@ref) do in a row of dexels, seen from the side, and what each
dexel measures. Without `thresholds_keV` the dexels are a scintillator on photodiodes: every stop
glows, and each dexel **adds up** the light. With thresholds they count: each dexel's charge makes a
pulse, and the highest threshold it crosses is the bin that **counts** one.
"""
function dexel_movie(
    record::TrackRecord;
    pitch_mm,
    septum_mm::Real = 0.0,
    thresholds_keV = nothing,
    material::AbstractString,
    dexels::Integer = 3,
    photons::Integer = 8,
)
    counting = thresholds_keV !== nothing
    E = record.energy_keV
    depth = record.detector.thickness_mm
    p = pitch_mm[1]
    half = dexels ÷ 2
    dexel_of(q) = begin
        i = round(Int, q[1] / p)
        # (only this row of dexels is in the picture, and only the crystal makes a signal)
        abs(i) <= half &&
            abs(q[2]) < pitch_mm[2] / 2 &&
            0 <= q[3] <= depth &&
            abs(q[1] - i * p) <= (p - septum_mm) / 2 ?
            i :
            nothing
    end
    m = Movie(
        1200,
        640;
        description = "Photons of $(round(Int, E)) keV stop in a row of $(material) dexels, and each dexel $(counting ? "counts pulses above its thresholds" : "adds up the light").",
    )

    # the row of dexels, to scale
    scale = min(530 / (dexels * p), 330 / depth)
    cx, top = 375.0, 130.0
    bottom = top + depth * scale
    project(q) = (cx + q[1] * scale, top + q[3] * scale)
    left = cx - dexels * p * scale / 2
    box = (30.0, 78.0, 690.0, bottom + 46)
    text!(
        m,
        cx,
        44,
        "$(round(Int, E)) keV Photons in $(material)";
        size = 26,
        bold = true,
        anchor = "middle",
    )
    rect!(
        m,
        left,
        top,
        dexels * p * scale,
        depth * scale;
        fill = septum_mm > 0 ? MOVIE_COLORS.gap : MOVIE_COLORS.crystal,
        stroke = MOVIE_COLORS.edge,
    )
    w = (p - septum_mm) * scale
    for i in (-half):half
        x = cx + i * p * scale
        septum_mm > 0 &&
            rect!(m, x - w / 2, top, w, depth * scale; fill = MOVIE_COLORS.crystal)
        septum_mm > 0 ||
            i == -half ||
            line!(
                m,
                ((x - p * scale / 2, top), (x - p * scale / 2, bottom));
                color = MOVIE_COLORS.edge,
                width = 1,
                dash = "4 5",
            )
        rect!(m, x - 0.42w, bottom + 3, 0.84w, 10; fill = MOVIE_COLORS.metal)
    end
    text!(
        m,
        left - 14,
        top + depth * scale / 2,
        string(round(depth; digits = 1), " mm");
        size = 20,
        color = MOVIE_COLORS.muted,
        anchor = "end",
    )
    text!(
        m,
        left + dexels * p * scale + 14,
        bottom + 14,
        counting ? "Pixel Electrodes" : "Photodiodes";
        size = 20,
        color = MOVIE_COLORS.muted,
    )

    # the signal of each dexel
    x0, x1, base, tall = 770.0, 1180.0, counting ? 430.0 : 500.0, counting ? 330.0 : 390.0
    text!(
        m,
        (x0 + x1) / 2,
        44,
        counting ? "Each Dexel's Pulse (keV)" : "Each Dexel Adds Up Its Light (keV)";
        size = 26,
        bold = true,
        anchor = "middle",
    )
    line!(m, ((x0, base), (x1, base)); color = MOVIE_COLORS.edge)
    slot = (x1 - x0) / dexels
    bar_x(i) = x0 + (i + half + 0.5) * slot

    chosen = _showcase(record, dexel_of, depth, photons)
    speed = 380 / scale # mm/s
    signals = [Dict{Int, Float64}() for _ in chosen]
    for (k, e) in enumerate(chosen), s in photon_story(record, e).stops
        i = dexel_of(s.point)
        i === nothing || (signals[k][i] = get(signals[k], i, 0.0) + s.energy_keV)
    end
    full = counting ?
        1.12 * E :
        1.12 * maximum(i -> sum(get(s, i, 0.0) for s in signals), (-half):half)
    height(e) = tall * e / full
    if counting
        for (b, t) in enumerate(thresholds_keV)
            y = base - height(t)
            line!(
                m,
                ((x0, y), (x1, y));
                color = MOVIE_COLORS.electron,
                width = 2,
                dash = "8 6",
            )
            text!(
                m,
                x0 - 8,
                y + 7,
                t;
                size = 20,
                color = MOVIE_COLORS.electron,
                anchor = "end",
            )
        end
        line!(
            m,
            ((x0, base - height(E)), (x1, base - height(E)));
            color = MOVIE_COLORS.photon,
            width = 1.5,
        )
        text!(
            m,
            x0 - 8,
            base - height(E) + 1,
            round(Int, E);
            size = 20,
            color = MOVIE_COLORS.photon,
            anchor = "end",
        )
    end

    clock = 0.4
    bars = Dict(i => (Float64[], Float64[]) for i in (-half):half)
    bins = counting ? zeros(Int, length(thresholds_keV)) : Int[]
    bin_changes = [(Float64[], Int[]) for _ in bins]
    total = Dict(i => 0.0 for i in (-half):half)
    number_times = Float64[]
    for (k, e) in enumerate(chosen)
        # the photon enters the picture at `clock`
        entry = first(filter(s -> s.event == e, record.steps)).start
        lead = ((-entry[3]) - (top - box[2]) / scale) / speed
        story = photon_story(record, e; start = clock - lead, speed)
        push!(number_times, clock)
        done = clock + (bottom - box[2]) / (speed * scale)
        for s in story.stops
            i = dexel_of(s.point)
            x, y = project(s.point)
            box[1] < x < box[3] && top <= y <= bottom || continue
            s.process in ("phot", "compt") && s.energy_keV > 1 || continue
            arrive = s.time + 0.55
            if counting
                # the charge drifts down to the electrodes and spreads
                drift!(
                    m,
                    (x, y),
                    (x, bottom),
                    s.time,
                    arrive;
                    r = (5, 5 + 0.03 * (bottom - y)),
                    color = MOVIE_COLORS.photon,
                )
            elseif i !== nothing
                # the glow, and its light kept in the dexel by the reflector
                ellipse!(
                    m,
                    x,
                    y,
                    20;
                    fill = MOVIE_COLORS.light,
                    opacity = 0.45,
                    from = s.time,
                    until = arrive,
                )
                walls = cx + i * p * scale .+ (-w / 2, w / 2)
                drop = (bottom - y) / 3
                for (a, b) in ((walls[1], walls[2]), (walls[2], walls[1]))
                    zigzag = [(x, y), (a, y + drop), (b, y + 2drop), ((a + b) / 2, bottom)]
                    trail!(
                        m,
                        zigzag,
                        range(s.time, arrive; length = 4);
                        color = MOVIE_COLORS.light,
                        width = 2,
                        head = 0,
                        until = arrive + 0.15,
                        fade = 0,
                    )
                end
            end
            ellipse!(
                m,
                x,
                y,
                6;
                fill = MOVIE_COLORS.electron,
                from = s.time,
                until = arrive + 1.1,
            )
            done = max(done, arrive)
        end
        for (i, energy) in signals[k]
            at = maximum(s.time + 0.55 for s in story.stops if dexel_of(s.point) == i)
            total[i] = counting ? energy : total[i] + energy
            push!(bars[i][1], at)
            push!(bars[i][2], total[i])
        end
        finish = done + (counting ? 1.1 : 0.55)
        if counting
            for (i, energy) in signals[k]
                b = findlast(<=(energy), thresholds_keV)
                b === nothing && continue
                bins[b] += 1
                push!(bin_changes[b][1], done + 0.35 + 0.02 * (i + half))
                push!(bin_changes[b][2], bins[b])
            end
            for i in keys(signals[k])
                push!(bars[i][1], finish)
                push!(bars[i][2], 0.0)
            end
        end
        _draw_story!(m, story, project, box; until = finish, fade = 0)
        clock = finish + 0.15
    end
    for i in (-half):half
        times, values = bars[i]
        bar!(m, bar_x(i) - 0.3slot, base, 0.6slot, times, height.(values))
        counter!(
            m,
            bar_x(i),
            base + 28,
            times,
            [v > 0 ? string(round(Int, v)) : "" for v in values];
            start = counting ? "" : "0",
            size = 22,
            anchor = "middle",
            color = MOVIE_COLORS.kept,
            bold = true,
        )
    end
    if counting
        bw = (x1 - x0 + 60) / length(bins)
        for b in eachindex(bins)
            x = x0 - 60 + (b - 1) * bw
            upper = b < length(bins) ? "–$(thresholds_keV[b + 1])" : "+"
            rect!(m, x + 4, 482, bw - 8, 82; stroke = MOVIE_COLORS.edge, radius = 8)
            text!(
                m,
                x + bw / 2,
                508,
                "$(thresholds_keV[b])$(upper) keV";
                size = 18,
                color = MOVIE_COLORS.muted,
                anchor = "middle",
            )
            counter!(
                m,
                x + bw / 2,
                550,
                bin_changes[b]...;
                size = 34,
                bold = true,
                anchor = "middle",
            )
        end
    else
        text!(
            m,
            (x0 + x1) / 2,
            566,
            "Left, Hit and Right Dexel";
            size = 20,
            color = MOVIE_COLORS.muted,
            anchor = "middle",
        )
    end
    counter!(
        m,
        30,
        44,
        number_times,
        ["$(k) / $(length(chosen))" for k in eachindex(chosen)];
        start = "",
        size = 22,
        color = MOVIE_COLORS.muted,
    )
    entries = Any[
        (MOVIE_COLORS.photon, "Photon", :line),
        (MOVIE_COLORS.xray, "Characteristic X Ray", :line),
        (MOVIE_COLORS.electron, "Energy Left", :dot),
    ]
    push!(
        entries,
        counting ?
            (MOVIE_COLORS.photon, "Charge (Drawn)", :dot) :
            (MOVIE_COLORS.light, "Light (Drawn)", :line),
    )
    _legend!(m, 30, 618, entries)
    m.seconds[] = clock + 2.0
    return m
end

# -----------------------------------------------------------------------------
# A patient in the fan beam, without and with a grid
# -----------------------------------------------------------------------------

"""
    fan_movie(record, scanner, scanner_with_grid; photons = 90, interval = 0.16) -> Movie

The photons of a [`TrackRecord`](@ref) of a [`CylinderPhantom`](@ref) in a fan beam
([`FocalSpot`](@ref)) that leave it toward the detector, twice: on a detector without an anti-scatter
grid and on the same with one. A photon that arrives at an angle to the grid's walls passes with the
chance their shadow leaves it.
"""
function fan_movie(
    record::TrackRecord,
    bare::ScatterScanner,
    gridded::ScatterScanner;
    photons::Integer = 90,
    interval::Real = 0.16,
    title::AbstractString = "",
)
    phantom = record.detector
    sdd = bare.source_to_detector_mm
    fan = bare.fan_deg
    m = Movie(
        1200,
        760;
        description = "Photons cross a patient to the detector; without a grid many scattered photons are recorded, with a grid few are.",
    )
    scale = 500 / sdd
    rng = Xoshiro(1)

    # each photon's way to the detector's arc, from its last step in the patient
    arrivals = NamedTuple[]
    fired = 0
    for event in eachindex(record.edep_keV)
        length(arrivals) >= photons && break
        fired = event
        steps = filter(s -> s.event == event && s.particle === :primary, record.steps)
        isempty(steps) && continue
        scattered = count(s -> s.process in ("compt", "Rayl"), steps)
        last_step = last(steps)
        last_step.process == "phot" && continue
        d = last_step.stop .- last_step.start
        n = sqrt(sum(abs2, d))
        n > 0 || continue
        d = d ./ n
        a = last_step.start
        # where the ray meets the cylinder of radius `sdd` around the focal spot
        A = d[1]^2 + d[2]^2
        B = a[1] * d[1] + a[2] * d[2]
        C = a[1]^2 + a[2]^2 - sdd^2
        A > 0 || continue
        s = (-B + sqrt(max(B^2 - A * C, 0))) / A
        hit = a .+ s .* d
        γ = atand(hit[1], hit[2])
        abs(γ) <= fan / 2 && abs(hit[3]) <= bare.z_half_mm || continue
        # the ray's slope to the walls, which point at the focal spot, across the fan and along z
        radial = (sind(γ), cosd(γ))
        forward = d[1] * radial[1] + d[2] * radial[2]
        across = abs(d[1] * radial[2] - d[2] * radial[1]) / forward
        along = abs(d[3] / forward - hit[3] / sdd)
        open_(slope, opening) = isfinite(opening) ?
            max(0.0, 1 - gridded.grid_height_mm * slope / opening) :
            1.0
        chance = open_(across, gridded.grid_opening_mm[1]) *
            (gridded.grid === :both ? open_(along, gridded.grid_opening_mm[2]) : 1.0)
        points = [[(s.start[1], s.start[2]) for s in steps]; (hit[1], hit[2])]
        push!(
            arrivals,
            (; points, scattered = scattered > 0, passes = scattered == 0 ||
                rand(rng) < chance),
        )
    end

    finish = 0.0
    for (k, (name, grid)) in enumerate((("No Grid", false), ("With the Grid", true)))
        cx, top = 300 + 600 * (k - 1), 84.0
        project(q) = (cx + q[1] * scale, top + q[2] * scale)
        text!(m, cx, 44, name; size = 28, bold = true, anchor = "middle")
        edge(r) = [
            project((r * sind(γ), r * cosd(γ)))
            for γ in range(-fan / 2, fan / 2; length = 60)
        ]
        rim = edge(sdd)
        line!(
            m,
            [project((0, 0)); rim; project((0, 0))];
            color = MOVIE_COLORS.photon,
            width = 1,
            opacity = 0.3,
            fill = "#f5f8fc",
        )
        centre = project(phantom.centre_mm)
        ellipse!(
            m,
            centre...,
            (phantom.semi_axes_mm .* scale)...;
            fill = MOVIE_COLORS.patient,
            stroke = MOVIE_COLORS.photon,
        )
        for insert in phantom.inserts
            x, y = project(phantom.centre_mm .+ (insert.x_mm, insert.y_mm))
            ellipse!(
                m,
                x,
                y,
                (insert.semi_axes_mm .* scale)...;
                fill = insert.material.density < 0.5 ? "#ffffff" : MOVIE_COLORS.gap,
                stroke = MOVIE_COLORS.edge,
                width = 1,
            )
        end
        line!(m, edge(sdd + 12); color = MOVIE_COLORS.metal, width = 9)
        # (its walls, drawn every 1.2°: a real grid has one per dexel)
        grid &&
            for γ in range(-fan / 2, fan / 2; step = 1.2)
                line!(
                    m,
                    (
                        project(((sdd - 26) * sind(γ), (sdd - 26) * cosd(γ))),
                        project((sdd * sind(γ), sdd * cosd(γ))),
                    );
                    color = MOVIE_COLORS.metal,
                    width = 2,
                )
            end
        ellipse!(m, project((0, 0))..., 7; fill = MOVIE_COLORS.ink)
        primary, scatter, stopped = (Float64[], Int[]),
            (Float64[], Int[]),
            (Float64[], Int[])
        counts = zeros(Int, 3)
        for (j, a) in enumerate(arrivals)
            t0 = 0.4 + (j - 1) * interval
            points = map(project, a.points)
            path = [0.0; cumsum(hypot.(diff(first.(points)), diff(last.(points))))]
            times = t0 .+ path ./ 620
            recorded = !grid || a.passes
            color = a.scattered ? MOVIE_COLORS.xray : MOVIE_COLORS.photon
            trail!(
                m,
                points,
                times;
                color,
                width = 2,
                head = 3.5,
                until = last(times) + 0.5,
                fade = recorded ? 0.14 : 0,
            )
            x, y = last(points)
            recorded ?
                ellipse!(m, x, y + 6, 4.5; fill = color, from = last(times)) :
                text!(
                    m,
                    x,
                    y + 2,
                    "×";
                    size = 26,
                    color = MOVIE_COLORS.electron,
                    anchor = "middle",
                    bold = true,
                    from = last(times),
                    until = last(times) + 0.6,
                )
            which = a.scattered ? (recorded ? 2 : 3) : 1
            counts[which] += 1
            series = (primary, scatter, stopped)[which]
            push!(series[1], last(times))
            push!(series[2], counts[which])
            finish = max(finish, last(times))
        end
        entries = (
            (primary, "Primary", MOVIE_COLORS.photon),
            (scatter, "Scatter Recorded", MOVIE_COLORS.xray),
            (stopped, "Scatter Stopped", MOVIE_COLORS.electron),
        )
        for (c, (series, words, color)) in enumerate(entries)
            x = cx + (c - 2) * 190
            counter!(m, x, 672, series...; size = 36, bold = true, color, anchor = "middle")
            text!(
                m,
                x,
                700,
                words;
                size = 20,
                color = MOVIE_COLORS.muted,
                anchor = "middle",
            )
        end
    end
    text!(
        m,
        600,
        742,
        "$(length(arrivals)) Photons Reached the Detector of $(fired) Fired; the Rest Stayed in the Patient or Missed It";
        size = 20,
        color = MOVIE_COLORS.muted,
        anchor = "middle",
    )
    m.seconds[] = finish + 3
    return m
end

# -----------------------------------------------------------------------------
# The kernel under a ray that crosses the patient
# -----------------------------------------------------------------------------

"""
    kernel_movie(angles_deg, curves, offsets_mm; semi_axes_mm, source_to_isocenter_mm, names) -> Movie

A ray moves across a patient (an elliptical cylinder) and, below, the scatter it sends to each of
several detectors: `curves[k][:, j]` is detector `k`'s kernel over `angles_deg` with the ray at
`offsets_mm[j]` from the axis, in any unit that the detectors share.
"""
function kernel_movie(
    angles_deg,
    curves,
    offsets_mm;
    semi_axes_mm,
    source_to_isocenter_mm::Real,
    names,
    colors = (MOVIE_COLORS.xray, MOVIE_COLORS.kept),
    unit::AbstractString = "",
    step::Real = 0.45,
)
    m = Movie(
        1200,
        720;
        description = "A ray moves from the center of a patient to the edge; the scatter it sends to the detector follows it and changes shape.",
    )
    # there and back
    order = [eachindex(offsets_mm); reverse(eachindex(offsets_mm))[2:(end - 1)]]
    times = [0.0; (1:(length(order))) .* step]
    closed = [order; first(order)]
    T = last(times)
    m.seconds[] = T
    x(γ) = 80 + 1040 * (γ - first(angles_deg)) / (last(angles_deg) - first(angles_deg))
    # the patient in the fan's own coordinates: at angle γ, and along the ray to scale
    scale = 250 / (2 * semi_axes_mm[2])
    sid = source_to_isocenter_mm
    outline = [
        (asind(clamp(semi_axes_mm[1] * cosd(t) / sid, -1, 1)), semi_axes_mm[2] * sind(t))
        for t in 0:4:360
    ]
    line!(
        m,
        [(x(γ), 210 + y * scale) for (γ, y) in outline];
        color = MOVIE_COLORS.photon,
        fill = MOVIE_COLORS.patient,
    )
    text!(m, 80, 44, "One Ray at a Time Through the Patient"; size = 26, bold = true)
    ray = [asind(o / sid) for o in offsets_mm]
    xs = _n.(x.(ray[closed]))
    push!(
        m.parts,
        string(
            "<line y1=\"70\" y2=\"655\" x1=\"",
            first(xs),
            "\" x2=\"",
            first(xs),
            "\" stroke=\"",
            MOVIE_COLORS.photon,
            "\" stroke-width=\"4\">",
            _animate("x1", times, xs, T),
            _animate("x2", times, xs, T),
            "</line>",
        ),
    )
    text!(
        m,
        80,
        388,
        "Scatter It Sends to the Detector$(isempty(unit) ? "" : " ($(unit))")";
        size = 26,
        bold = true,
    )
    base, tall = 655, 225
    highest = maximum(maximum, curves)
    line!(m, ((80, base), (1120, base)); color = MOVIE_COLORS.edge)
    for γ in range(ceil(first(angles_deg) / 10) * 10, last(angles_deg); step = 10)
        text!(
            m,
            x(γ),
            base + 27,
            string(round(Int, γ), "°");
            size = 20,
            color = MOVIE_COLORS.muted,
            anchor = "middle",
        )
    end
    text!(m, 600, base + 54, "Angle Across the Fan"; size = 21, anchor = "middle")
    for (curve, color, name, k) in zip(curves, colors, names, eachindex(curves))
        shape(j) = "M$(_n(x(first(angles_deg)))) $(base)" *
            join(
                string("L", _n(x(γ)), " ", _n(base - tall * v / highest))
                for (γ, v) in zip(angles_deg, curve[:, j])
            ) *
            "L$(_n(x(last(angles_deg)))) $(base)"
        push!(
            m.parts,
            string(
                "<path d=\"",
                shape(first(order)),
                "\" fill=\"",
                color,
                "\" fill-opacity=\"0.22\" stroke=\"",
                color,
                "\" stroke-width=\"3\">",
                _animate("d", times, shape.(closed), T),
                "</path>",
            ),
        )
        _legend!(m, 80, 396 + 30 * k, ((color, name, :line),); size = 21)
    end
    return m
end
