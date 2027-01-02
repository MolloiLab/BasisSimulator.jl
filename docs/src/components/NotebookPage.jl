# NotebookPage — embeds Snapshot's scoped Pluto fragment directly inside the
# Therapy route. Used by per-slug routes registered in docs/app.jl.
#
# `export_notebooks()` writes both a standalone `<slug>.html` and a native
# `<slug>.fragment.html`. The fragment wraps its CSS in `@scope
# (.snap-notebook)`, so Pluto styling cannot leak into the docs shell and the
# notebook reads as ordinary page content instead of a nested iframe viewport.

# titles, numbers and order: shared with the gallery
isdefined(@__MODULE__, :NOTEBOOK_GROUPS) ||
    include(joinpath(@__DIR__, "..", "notebook_index.jl"))

"""The notebook's sections, `(id, label)` for every second-level heading, for the page's table of contents."""
function _notebook_sections(html::AbstractString)
    unescape(s) = replace(
        s,
        r"&#(\d+);" => m -> string(Char(parse(Int, m[3:end - 1]))),
        "&amp;" => "&",
        "&lt;" => "<",
        "&gt;" => ">",
        "&quot;" => "\"",
    )
    return [
        (unescape(m[1]), unescape(strip(replace(m[2], r"<[^>]+>" => ""))))
        for m in eachmatch(r"<h2\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</h2>"s, html)
    ]
end

"""The notebook with every section of its Appendix (second-level headings after the heading `Appendix`) as a closed
drop-down, its heading the label: the lesson ends where the appendix starts, and the code behind it stays one click away."""
function _fold_appendix(html::AbstractString)
    appendix = findfirst("<h1 id=\"Appendix\">", html)
    appendix === nothing && return html
    cell = r"<div class=\"pl-cell\"><pluto-output[^>]*><div class=\"markdown\"><h2\b"
    starts = [m.offset for m in eachmatch(cell, html) if m.offset > first(appendix)]
    isempty(starts) && return html
    # the cells end where the page's own scripts begin
    stop = findnext("\n</div>\n<script", html, last(starts))
    stop === nothing && return html
    io = IOBuffer()
    print(io, SubString(html, 1, prevind(html, first(starts))))
    for (k, start) in pairs(starts)
        last_byte = k == length(starts) ? first(stop) : prevind(html, starts[k + 1])
        section = SubString(html, start, last_byte)
        heading = match(r"<h2\b.*?</h2>"s, section).match
        body = replace(section, heading => ""; count = 1)
        print(
            io,
            "<details class=\"bs-fold\"><summary>",
            heading,
            "</summary>",
            body,
            "</details>\n",
        )
    end
    print(io, SubString(html, nextind(html, first(stop))))
    return String(take!(io))
end

const _NOTEBOOK_GITHUB_BASE = "https://github.com/MolloiLab/BasisSimulator.jl/blob/main/docs/notebooks"
const _MC_NOTEBOOK_GITHUB_BASE = "https://github.com/MolloiLab/BasisSimulator.jl/blob/main/lib/BasisMonteCarlo/docs/notebooks"

"""The notebooks that have a page, in the gallery's order: every
rendered fragment with its source, less those `BASISSIM_SKIP_NOTEBOOKS` leaves out (a trailing `*` matches a prefix, as in app.jl)."""
function _notebook_neighbours(static_dir::AbstractString)
    patterns = strip.(split(
        get(ENV, "BASISSIM_SKIP_NOTEBOOKS", ""),
        ",";
        keepempty = false,
    ))
    skipped(s) = any(p -> endswith(p, "*") ? startswith(s, chop(p)) : s == p, patterns)
    docs_dir = joinpath(static_dir, "..")
    source(s) = startswith(s, "mc-") ?
        joinpath(
            docs_dir,
            "..",
            "lib",
            "BasisMonteCarlo",
            "docs",
            "notebooks",
            "$(chopprefix(s, "mc-")).jl",
        ) :
        joinpath(docs_dir, "notebooks", "$(s).jl")
    slugs = [
        chopsuffix(f, ".fragment.html")
        for f in readdir(static_dir)
        if endswith(f, ".fragment.html")
    ]
    return in_gallery_order(filter(s -> !skipped(s) && isfile(source(s)), slugs))
end

"""A glass tile to the previous or next notebook, at the foot of a notebook page."""
function _notebook_neighbour_tile(BASE, slug, direction::Symbol)
    numeral, name = notebook_number(slug), notebook_title(slug)
    previous = direction === :previous
    return A(
        :href => "$(BASE)/examples/$(slug)/",
        :class =>
            "bs-tile p-5 sm:p-6 gap-1.5 " *
                (previous ? "items-start text-left" : "items-end text-right"),
        Span(:class => "bs-eyebrow text-[0.6875rem]", previous ? "← Previous" : "Next →"),
        Span(
            :class => "bs-tile-title bs-title text-xl sm:text-2xl",
            Span(:class => "bs-numeral", numeral),
            " ",
            name,
        ),
    )
end

"""Every notebook of this one's package, group by group, with this one marked: the way around the series."""
function _notebook_series(BASE, slug, live)
    k = findfirst(
        p -> any(g -> g[1] in p[5] && slug in g[4], NOTEBOOK_GROUPS),
        NOTEBOOK_PARTS,
    )
    k === nothing && return Fragment()
    id, package, _, _, group_ids = NOTEBOOK_PARTS[k]
    rows = [
        (g[1], g[2], filter(in(live), g[4]))
        for g in NOTEBOOK_GROUPS
        if g[1] in group_ids
    ]
    rows = filter(r -> !isempty(r[3]), rows)
    return Nav(
        Symbol("aria-label") => "Notebooks of $(package)",
        :class => "bs-island px-5 sm:px-8 py-5 sm:py-6 space-y-3.5",
        A(
            :href => "$(BASE)/examples/#$(id)",
            :class => "bs-eyebrow block text-[0.6875rem] no-underline hover:opacity-75",
            "$(package) · $(sum(length(r[3]) for r in rows)) notebooks",
        ),
        [
            Div(
                :class => "lg:flex lg:items-baseline",
                Span(
                    :class =>
                        "bs-body text-[0.9375rem] block pb-1.5 lg:pb-0 lg:w-44 lg:shrink-0",
                    title,
                ),
                Div(
                    :class => "flex flex-wrap items-center gap-1.5",
                    [
                        A(
                            :href => "$(BASE)/examples/$(s)/",
                            :title => notebook_title(s),
                            (s == slug ? (Symbol("aria-current") => "page",) : ())...,
                            :class =>
                                "bs-pill bs-pill-sm" * (s == slug ? " bs-pill-on" : ""),
                            Span(
                                :class => "bs-numeral",
                                last(split(notebook_number(s), " ")),
                            ),
                            notebook_short(s),
                        )
                        for s in slugs
                    ]...,
                ),
            )
            for (_, title, slugs) in rows
        ]...,
    )
end

function NotebookPage(slug::AbstractString)
    BASE = get(ENV, "BASISSIM_BASE", "")
    numeral, name = notebook_number(slug), notebook_title(slug)
    is_mc = startswith(slug, "mc-")
    # A BasisMonteCarlo notebook's slug is `mc-` and the stem of its file in lib/BasisMonteCarlo.
    github_src_url = is_mc ?
        "$(_MC_NOTEBOOK_GITHUB_BASE)/$(chopprefix(slug, "mc-")).jl" :
        "$(_NOTEBOOK_GITHUB_BASE)/$(slug).jl"
    static_dir = normpath(joinpath(@__DIR__, "..", "..", "notebooks-static"))
    fragment_path = joinpath(static_dir, "$(slug).fragment.html")
    isfile(fragment_path) ||
        error(
            "Missing notebook fragment $(fragment_path). Run `docs/render_notebooks.sh $(slug)`.",
        )
    notebook_html = _fold_appendix(replace(
        read(fragment_path, String),
        "__BASISSIM_NOTEBOOKS_BASE__" => "$(BASE)/notebooks-static",
    ))
    order = _notebook_neighbours(static_dir)
    k = findfirst(==(slug), order)
    previous = k === nothing || k == 1 ? nothing : order[k - 1]
    next = k === nothing || k == length(order) ? nothing : order[k + 1]

    # The notebook takes the page's width beside its table of contents (see `PageWithTOC`), floating in a large
    # glass island; its prose keeps a readable measure while figures and code use the width (input.css,
    # "Notebook pages").
    return PageWithTOC(
        _notebook_sections(notebook_html),
        Div(
            :class => "space-y-8 sm:space-y-10",
            # Back pill (left) + source pill (right)
            Div(
                :class => "flex items-center justify-between gap-3",
                A(
                    :href => "$(BASE)/examples/",
                    :class => "bs-pill bs-pill-sm",
                    "← Examples",
                ),
                A(
                    :href => github_src_url,
                    :target => "_blank",
                    :rel => "noopener",
                    :class => "bs-pill bs-pill-sm",
                    RawHtml(GITHUB_ICON),
                    Span(:class => "hidden sm:inline", "View Source"),
                ),
            ),
            # The title: the numeral in violet italic, then the name
            Div(
                :class => "relative space-y-4",
                Div(:class => "bs-glow"),
                P(
                    :class => "relative bs-eyebrow",
                    is_mc ?
                        "BasisMonteCarlo.jl · Pluto notebook" :
                        "BasisSimulator.jl · Pluto notebook",
                ),
                H1(
                    :class => "relative bs-display text-[2.5rem] sm:text-6xl",
                    Span(:class => "bs-numeral", numeral),
                    Span(:class => "bs-muted font-normal", " · "),
                    name,
                ),
            ),
            _notebook_series(BASE, slug, order),
            # Native inline notebook — scoped Pluto/Snapshot styles, one page scroll, inherited Therapy theme, no
            # nested viewport or iframe chrome. The fragment stays real DOM and theme-aware inside the island.
            Div(
                :class => "bs-island px-4 sm:px-10 lg:px-14 py-7 sm:py-12",
                RawHtml(notebook_html),
            ),
            # Onward: the neighboring notebooks, and the way back to the gallery
            Div(
                :class => "grid grid-cols-1 sm:grid-cols-2 gap-4 sm:gap-5 pt-2",
                previous === nothing ?
                    Div(:class => "hidden sm:block") :
                    _notebook_neighbour_tile(BASE, previous, :previous),
                next === nothing ?
                    Div(:class => "hidden sm:block") :
                    _notebook_neighbour_tile(BASE, next, :next),
            ),
            Div(
                :class => "flex justify-center",
                A(:href => "$(BASE)/examples/", :class => "bs-pill", "← All Examples"),
            ),
        ),
    )
end
