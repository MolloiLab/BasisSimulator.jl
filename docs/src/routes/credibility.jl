# Credibility — the tests of `credibility/tests.jl`, their results and the bench comparison, laid
# out by the categories of FDA's 2023 guidance on computational modeling. The texts, limits,
# results and listings are read from `credibility/` when the page is built.

import TOML

module CredibilityTests
    include(joinpath(@__DIR__, "..", "..", "..", "credibility", "tests.jl"))
end

let ROOT = joinpath(@__DIR__, "..", "..", "..", "credibility")
    source = read(joinpath(ROOT, "tests.jl"), String)
    report = TOML.parsefile(joinpath(ROOT, "results.toml"))
    bench = [
        split(line, ',')
        for line in Iterators.drop(
            eachline(joinpath(ROOT, "bench", "gammex472_fbp.csv")),
            1,
        )
        if !isempty(line)
    ]

    violet, cyan, amber, red, green = "#7c3aed", "#0891b2", "#f59e24", "#cb3c33", "#389826"
    colors = (violet, cyan, amber, red, green)

    # ─── Drawing ────────────────────────────────────────────────────────────────────────────
    text(
        x,
        y,
        s;
        anchor = "middle",
        size = 15,
        weight = 400,
        fill = "currentColor",
    ) = """<text x="$(x)" y="$(y)" text-anchor="$(anchor)" font-size="$(size)" font-weight="$(weight)" fill="$(fill)">$(s)</text>"""
    line(
        x1,
        y1,
        x2,
        y2;
        color = "currentColor",
        width = 2,
        dash = "",
        opacity = 1,
    ) = """<line x1="$(x1)" y1="$(y1)" x2="$(x2)" y2="$(y2)" stroke="$(color)" stroke-width="$(width)" stroke-dasharray="$(dash)" opacity="$(opacity)"/>"""
    circle(
        x,
        y,
        r;
        fill = "none",
        stroke = "none",
        opacity = 1,
    ) = """<circle cx="$(x)" cy="$(y)" r="$(r)" fill="$(fill)" stroke="$(stroke)" stroke-width="2" fill-opacity="$(opacity)"/>"""
    box(
        x,
        y,
        w,
        h;
        fill = "none",
        stroke = "none",
        opacity = 1,
    ) = """<rect x="$(x)" y="$(y)" width="$(w)" height="$(h)" rx="4" fill="$(fill)" stroke="$(stroke)" stroke-width="2" fill-opacity="$(opacity)"/>"""
    svg(w, h, label, parts...) = RawHtml(
        """<svg viewBox="0 0 $(w) $(h)" role="img" aria-label="$(label)" style="width:100%;height:auto;display:block">$(join(parts))</svg>""",
    )

    water = "#4063d8"
    detector(x) = box(x, 45, 12, 130; fill = violet, opacity = 0.85)
    tube(x, y) = circle(x, y, 9; fill = amber)
    drawings = Dict(
        "V1" =>
            () -> join((
                text(x + 45, 30, name; weight = 600) *
                    box(x, 45, 90, 90; fill, stroke = fill, opacity = 0.25) *
                    line(x - 25, 90, x, 90; color = amber, width = 14) *
                    line(x, 90, x + 90, 90; color = amber, width = (14 + out) / 2) *
                    line(x + 90, 90, x + 118, 90; color = amber, width = out)
                for (x, name, fill, out) in (
                    (40, "Water", water, 10),
                    (215, "Aluminum", "#8a8680", 6),
                    (390, "Iodine", green, 2),
                )
            )) *
                text(
                    270,
                    175,
                    "The Same Beam Leaves Each Material With a Different Strength",
                ),
        "V2" =>
            () -> join(
                line(170 + 20k, 20, 170 + 20k, 180; width = 1, opacity = 0.2)
                for k in 0:10
            ) *
                join(
                    line(170, 20 + 20k, 370, 20 + 20k; width = 1, opacity = 0.2)
                    for k in 0:8
                ) *
                circle(270, 100, 75; fill = water, stroke = water, opacity = 0.2) *
                line(60, 70, 480, 70; color = amber) *
                line(201, 70, 339, 70; color = red, width = 6) *
                line(270, 100, 270, 70; dash = "4 4") *
                tube(60, 70) *
                detector(480) *
                text(282, 91, "d"; anchor = "start") *
                text(270, 197, "Length Inside = 2√(R² − d²)"; weight = 600, fill = red),
        "V3" =>
            () -> join(
                box(
                    60 + 28i,
                    48 + 28j,
                    26,
                    26;
                    fill = water,
                    opacity = 0.15 + 0.07 * ((3i + 5j) % 9),
                )
                for i in 0:3
                for j in 0:3
            ) *
                join(
                    box(
                        400 + 16i,
                        48 + 16j,
                        14,
                        14;
                        fill = violet,
                        opacity = 0.15 + 0.07 * ((2i + 5j) % 9),
                    )
                    for i in 0:4
                    for j in 0:6
                ) *
                line(195, 85, 375, 85; color = amber, width = 3) *
                """<path d="M375 77 L391 85 L375 93 Z" fill="$(amber)"/>""" *
                line(380, 125, 200, 125; color = cyan, width = 3) *
                """<path d="M200 117 L184 125 L200 133 Z" fill="$(cyan)"/>""" *
                text(287, 72, "Image to Rays"; fill = amber, weight = 600) *
                text(287, 150, "Rays to Image"; fill = cyan, weight = 600) *
                text(115, 188, "Image") *
                text(438, 188, "Rays"),
        "V4" =>
            () -> box(170, 40, 200, 120; fill = water, stroke = water, opacity = 0.2) *
                join(
                    line(60, y, stop, y; color, width = 5) *
                        text(52, y + 5, name; anchor = "end", size = 13)
                    for (y, stop, color, name) in (
                        (65, 245, red, "Weak"),
                        (100, 330, amber, "Medium"),
                        (135, 480, violet, "Strong"),
                    )
                ) *
                detector(480) *
                text(270, 185, "Water Stops the Weak X-Rays First"),
        "V5" =>
            () -> circle(270, 95, 75; fill = water, stroke = water, opacity = 0.25) *
                join(circle(270, 95, r; stroke = "currentColor") for r in (15, 35, 55)) *
                text(270, 100, "0"; weight = 700) *
                text(296, 100, "0"; weight = 700) *
                text(316, 100, "0"; weight = 700) *
                text(335, 100, "0"; weight = 700) *
                text(270, 192, "Every Ring of Water Must Read 0 HU"),
        "V6" =>
            () -> join(
                join(
                    circle(
                        x + 13 + 150 * mod(0.7549k, 1),
                        45 + 85 * mod(0.5698k, 1),
                        4;
                        fill = amber,
                    )
                    for k in 1:n
                ) *
                    box(x, 140, 176, 12; fill = violet, opacity = 0.85) *
                    text(x + 88, 28, name; weight = 600) *
                    text(x + 88, 175, note)
                for (x, n, name, note) in (
                    (60, 9, "Low Dose", "Few X-Rays: Grainy"),
                    (304, 45, "High Dose", "Many X-Rays: Smooth"),
                )
            ),
        "V7" =>
            () -> join(
                tube(70, y) *
                    line(80, y, 480, y; color, width = 4) *
                    text(120, y - 12, name; fill = color, weight = 600)
                for (y, color, name) in ((65, red, "80 kVp"), (135, violet, "140 kVp"))
            ) *
                box(200, 35, 180, 130; fill = water, stroke = water, opacity = 0.25) *
                text(290, 105, "20 cm"; weight = 700, size = 20) *
                detector(480) *
                text(290, 188, "Two Different Beams Must Find the Same Water"),
        "E1" =>
            () -> """<defs><radialGradient id="cupping"><stop offset="0" stop-color="#555"/><stop offset="1" stop-color="#ddd"/></radialGradient></defs>""" *
                """<circle cx="160" cy="95" r="70" fill="url(#cupping)"/>""" *
                text(160, 100, "Darker"; fill = "#ffffff") *
                text(160, 187, "The Uncorrected Image") *
                """<path d="M310 60 Q400 150 490 60" fill="none" stroke="$(violet)" stroke-width="4"/>""" *
                line(300, 60, 500, 60; dash = "5 5") *
                text(400, 45, "What Water Should Read") *
                text(400, 187, "CT Numbers Along the Middle"),
        "C1" =>
            () -> tube(60, 95) *
                line(70, 95, 200, 95; color = amber, width = 16) *
                box(130, 50, 16, 90; fill = "#8a8680", opacity = 0.9) *
                text(138, 38, "Filter") *
                box(200, 50, 90, 90; fill = "#8a8680", stroke = "#8a8680", opacity = 0.35) *
                text(245, 38, "Aluminum") *
                line(200, 95, 290, 95; color = amber, width = 12) *
                line(290, 95, 470, 95; color = amber, width = 8) *
                text(385, 78, "Half the Beam Is Left"; weight = 600) *
                line(200, 155, 290, 155; color = red) *
                text(245, 176, "Half-Value Layer"; fill = red, weight = 600),
    )

    ticks(lo, hi) = begin
        step = 10.0^floor(log10((hi - lo) / 4))
        step *= first(m for m in (1, 2, 5, 10) if (hi - lo) / (step * m) <= 5)
        collect((ceil(lo / step - 1.0e-9) * step):step:(hi + 1.0e-9 * step))
    end
    shown(v) = replace(
        isinteger(round(v; digits = 6)) ?
            string(round(Int, v)) :
            string(round(v; sigdigits = 3)),
        "-" => "−",
    )

    """The phantom scanned for real and in the simulator, each giving one number per rod."""
    function bench_drawing()
        phantom(x) = circle(x, 90, 62; fill = water, stroke = water, opacity = 0.2) *
            join(
                circle(
                    x + 42 * cospi(k / 4),
                    90 + 42 * sinpi(k / 4),
                    8;
                    fill = isodd(k) ? green : "#8a8680",
                    opacity = 0.35 + 0.08k,
                )
                for k in 0:7
            )
        gantry(x, color) = circle(x, 90, 80; stroke = color) *
            """<path d="M$(x - 7) 20 L$(x + 7) 20 L$(x) 32 Z" fill="$(amber)"/>"""
        return svg(
            540,
            210,
            "The same phantom on a physical and on a simulated scanner",
            gantry(130, "#8a8680"),
            phantom(130),
            gantry(410, violet),
            phantom(410),
            text(270, 96, "Same Number?"; weight = 600),
            line(222, 108, 318, 108; color = red, dash = "5 4"),
            text(130, 198, "Physical Scan"; weight = 600),
            text(410, 198, "Simulated Scan"; weight = 600),
        )
    end

    """The simulator (points) on the exact answer (lines), with the limit shaded when given."""
    function plot(series; x_label, y_label, log_y = false, band = nothing)
        W, H, left, right, top, bottom = 540, 320, 78, 16, 40, 58
        f(v) = log_y ? log10(v) : v
        xs = reduce(vcat, (s["x"] for s in series))
        ys = f.(reduce(vcat, (vcat(s["y"], s["expected"]) for s in series)))
        band === nothing || append!(ys, (-band, band))
        x0, x1 = extrema(xs)
        y0, y1 = extrema(ys)
        padx, pady = 0.05 * (x1 - x0), 0.08 * max(y1 - y0, 1.0e-9)
        x0, x1, y0, y1 = x0 - padx, x1 + padx, y0 - pady, y1 + pady
        X(v) = round(left + (v - x0) / (x1 - x0) * (W - left - right); digits = 1)
        Y(v) = round(H - bottom - (f(v) - y0) / (y1 - y0) * (H - top - bottom); digits = 1)
        parts = String[]
        band === nothing ||
            push!(
                parts,
                box(
                    left,
                    Y(band),
                    W - left - right,
                    Y(-band) - Y(band);
                    fill = green,
                    opacity = 0.12,
                ),
            )
        for v in ticks(x0, x1)
            push!(parts, line(X(v), H - bottom, X(v), top; width = 1, opacity = 0.12))
            push!(parts, text(X(v), H - bottom + 19, shown(v); size = 13))
        end
        for v in (log_y ? [k * 10.0^e for e in -1:1 for k in (1, 3)] : ticks(y0, y1))
            y0 <= f(v) <= y1 || continue
            push!(parts, line(left, Y(v), W - right, Y(v); width = 1, opacity = 0.12))
            push!(parts, text(left - 8, Y(v) + 4, shown(v); anchor = "end", size = 13))
        end
        for (k, s) in enumerate(series)
            order = sortperm(s["x"])
            path = join(("$(X(s["x"][i])),$(Y(s["expected"][i]))" for i in order), " ")
            push!(
                parts,
                """<polyline points="$(path)" fill="none" stroke="$(colors[k])" stroke-width="2" opacity="0.55"/>""",
            )
            stride = max(1, length(order) ÷ 24)
            for i in order[1:stride:end]
                push!(parts, circle(X(s["x"][i]), Y(s["y"][i]), 4.5; fill = colors[k]))
            end
            push!(parts, circle(left + 6 + 170 * (k - 1), 18, 5; fill = colors[k]))
            push!(
                parts,
                text(left + 16 + 170 * (k - 1), 23, s["name"]; anchor = "start", size = 13),
            )
        end
        push!(parts, text((left + W - right) / 2, H - 12, x_label; weight = 600))
        push!(
            parts,
            """<g transform="translate(18 $((top + H - bottom) / 2)) rotate(-90)">$(text(0, 0, y_label; weight = 600))</g>""",
        )
        return svg(W, H, "$(y_label) against $(x_label)", parts...)
    end

    # ─── The bench comparison ───────────────────────────────────────────────────────────────
    scanners = unique(first.(bench))
    short_names = (
        "GE Revolution",
        "Siemens Flash",
        "Canon Aquilion ONE",
        "Philips iCT",
        "Siemens Alpha",
    )
    pairs_of(scanner, metric) = [
        (parse(Float64, r[5]), parse(Float64, r[6]))
        for r in bench
        if r[1] == scanner && r[3] == metric && r[4] != "Water body (eroded)"
    ]
    average(v) = sum(v) / length(v)
    spread(v) = sqrt(sum(abs2, v .- average(v)) / (length(v) - 1))

    function bland_altman()
        W, H, left, right, top, bottom = 640, 380, 74, 14, 66, 58
        X(v) = round(left + (v + 100) / 1800 * (W - left - right); digits = 1)
        Y(v) = round(H - bottom - (v + 150) / 600 * (H - top - bottom); digits = 1)
        parts = String[]
        for v in 0:500:1500
            push!(parts, line(X(v), H - bottom, X(v), top; width = 1, opacity = 0.12))
            push!(parts, text(X(v), H - bottom + 19, shown(v); size = 13))
        end
        for v in -100:100:400
            push!(
                parts,
                line(
                    left,
                    Y(v),
                    W - right,
                    Y(v);
                    width = v == 0 ? 2 : 1,
                    opacity = v == 0 ? 0.6 : 0.12,
                ),
            )
            push!(parts, text(left - 8, Y(v) + 4, shown(v); anchor = "end", size = 13))
        end
        for (k, s) in enumerate(scanners)
            for (a, b) in pairs_of(s, "hu")
                push!(
                    parts,
                    circle(X((a + b) / 2), Y(b - a), 4; fill = colors[k], opacity = 0.6),
                )
            end
            x, y = left + 8 + 190 * ((k - 1) % 3), 18 + 22 * ((k - 1) ÷ 3)
            push!(parts, circle(x, y, 5; fill = colors[k]))
            push!(parts, text(x + 10, y + 5, short_names[k]; anchor = "start", size = 13))
        end
        push!(
            parts,
            text(
                (left + W - right) / 2,
                H - 12,
                "Mean of Physical and Simulated CT Number (HU)";
                weight = 600,
            ),
        )
        push!(
            parts,
            """<g transform="translate(18 $((top + H - bottom) / 2)) rotate(-90)">$(text(0, 0, "Simulated Minus Physical (HU)"; weight = 600))</g>""",
        )
        return svg(
            W,
            H,
            "Difference between simulated and physical CT numbers against their mean",
            parts...,
        )
    end

    categories = Dict(
        1 => "Code verification",
        2 => "Calibration",
        3 => "Bench test validation",
        6 => "Emergent behavior",
        7 => "Model plausibility",
    )

    """The function of `tests.jl` that a test runs, as written there."""
    function listing(name)
        start = first(findfirst("function $(name)()", source))
        stop = last(findnext("\nend\n", source, start))
        return String(strip(source[start:stop]))
    end

    () -> begin
        c(x) = Code(:class => "bs-code", x)
        rich(x) = x isa AbstractString ?
            [isodd(i) ? s : c(s) for (i, s) in enumerate(split(x, '`'))] :
            [x]
        p(xs...) = P(:class => "bs-prose", collect(Iterators.flatten(rich.(xs)))...)
        b(x) = Strong(:class => "bs-strong", x)
        link(href, x) = A(:href => href, :class => "bs-link", x)
        table(head, rows) = Div(
            :class => "bs-table-wrap",
            Table(
                :class => "bs-table",
                Thead(Tr([Th(h) for h in head]...)),
                Tbody([Tr([Td(rich(x)...) for x in row]...) for row in rows]...),
            ),
        )
        verdict(passed) = Span(
            :style =>
                "color:#fff;background:$(passed ? "#2f7d4f" : "#b3261e");border-radius:999px;padding:0.1rem 0.7rem;font-size:0.85rem;font-weight:600;white-space:nowrap",
            passed ? "Pass" : "Fail",
        )
        results = Dict(r["id"] => r for r in report["results"])
        tests = CredibilityTests.TESTS
        measured(t) = t.unit == "yes/no" ?
            (results[t.id]["passed"] ? "Yes" : "No") :
            strip(replace(
                "$(round(results[t.id]["value"]; sigdigits = 2)) $(t.unit)",
                " %" => "%",
                "e-14" => " × 10⁻¹⁴",
            ))

        function test_section(t)
            r = results[t.id]
            main = t.id == "V2" ? r["series"][1:1] : r["series"]
            return Fragment(
                H3(
                    :id => lowercase(t.id),
                    :class => "bs-h3",
                    "$(t.id). $(t.title) ",
                    verdict(r["passed"]),
                ),
                P(:class => "bs-lede", t.question),
                p(b("Why it matters. "), t.why),
                Div(
                    :style => "max-width:36rem;margin:0 auto 1.5rem",
                    svg(540, 200, t.title, drawings[t.id]()),
                ),
                p(b("The test. "), t.how),
                Div(
                    :style => "max-width:36rem;margin:0 auto 1.5rem",
                    plot(
                        main;
                        t.x_label,
                        t.y_label,
                        log_y = t.id == "V1",
                        band = t.id == "V5" ? t.limit : nothing,
                    ),
                    P(
                        :class => "bs-small",
                        "Points: the simulator. Lines: the answer it is compared with.",
                    ),
                ),
                t.id == "V2" ?
                    Div(
                        :style => "max-width:36rem;margin:0 auto 1.5rem",
                        plot(
                            r["series"][2:2];
                            x_label = "Voxel Size (mm)",
                            y_label = "Error (%)",
                        ),
                        P(
                            :class => "bs-small",
                            "Smaller voxels bring the answer closer to the formula, as they must.",
                        ),
                    ) :
                    Fragment(),
                table(
                    ["Limit, set before the run", "Result", "Compared with"],
                    [[t.criterion, b(measured(t)), t.reference]],
                ),
                p(b("Why this limit. "), t.reason),
                Details(
                    Summary(:class => "bs-small", "The code of this test"),
                    CodeBlock(listing(nameof(t.run))),
                ),
            )
        end

        ratio(scanner, metric) = begin
            q = [y / x for (x, y) in pairs_of(scanner, metric)]
            lo, hi = (string(rpad(round(v; digits = 2), 4, '0')) for v in extrema(q))
            lo == hi ? lo : "$(lo)–$(hi)"
        end
        signed(v) = (v < 0 ? "−" : "+") * string(round(abs(v); digits = 1))

        sections = [
            ("overview", "What Credibility Means"),
            ("summary", "Results at a Glance"),
            ("verification", "1. Checks Against Exact Answers"),
            ("calibration", "2. A Choice We Made, Checked"),
            ("bench", "3. Against Five Physical Scanners"),
            ("use", "What It Could Be Used For"),
            ("coverage", "What Is Covered and What Is Not"),
            ("repeat", "Run It Yourself"),
        ]
        passed = count(r -> r["passed"], report["results"])

        PageWithTOC(
            sections,
            Div(
                :class => "space-y-10 sm:space-y-12",
                PageHeader(
                    "Verification and validation",
                    ("Can You ", Span(:class => "bs-flourish", "Trust It?")),
                    "Every test asks one question, says why the answer matters, and sets its limit before it runs.",
                ),
                Div(
                    :class => "bs-island px-5 sm:px-10 lg:px-14 py-8 sm:py-12",
                    Div(
                        :class => "max-w-3xl mx-auto space-y-6",
                        H2(:id => "overview", :class => "bs-h2", "What Credibility Means"),
                        p(
                            "A simulator is useful only if there are good reasons to believe it. There are two ",
                            "different questions to answer:",
                        ),
                        p(
                            b("Verification: did we solve the equations correctly? "),
                            "We use cases simple enough to solve exactly by hand, such as a ray through a circle, ",
                            "and check that the program gets the same answer.",
                        ),
                        p(
                            b("Validation: are they the right equations? "),
                            "We scan a real object on a real scanner, simulate the same scan, and compare.",
                        ),
                        p(
                            "The tests follow the framework that the U.S. Food and Drug Administration (FDA) ",
                            "recommends for computer models in ",
                            link(
                                "https://www.fda.gov/regulatory-information/search-fda-guidance-documents/assessing-credibility-computational-modeling-and-simulation-medical-device-submissions",
                                "its 2023 guidance",
                            ),
                            ", which builds on the ASME V&V 40 standard. The FDA has not reviewed, qualified or ",
                            "endorsed BasisSimulator.",
                        ),
                        H2(:id => "summary", :class => "bs-h2", "Results at a Glance"),
                        p(
                            b("$(passed) of $(length(tests)) tests pass"),
                            " with BasisSimulator $(report["run"]["basissimulator"]) on Julia ",
                            "$(report["run"]["julia"]), run on $(report["run"]["date"]).",
                        ),
                        table(
                            ["Test", "Evidence", "Limit", "Result", ""],
                            [
                                [
                                    link("#$(lowercase(t.id))", "$(t.id). $(t.title)"),
                                    categories[t.category],
                                    t.criterion,
                                    measured(t),
                                    verdict(results[t.id]["passed"]),
                                ]
                                for t in tests
                            ],
                        ),
                        H2(
                            :id => "verification",
                            :class => "bs-h2",
                            "1. Checks Against Exact Answers",
                        ),
                        [test_section(t) for t in tests if t.category != 2]...,
                        H2(
                            :id => "calibration",
                            :class => "bs-h2",
                            "2. A Choice We Made, Checked",
                        ),
                        [test_section(t) for t in tests if t.category == 2]...,
                        H2(
                            :id => "bench",
                            :class => "bs-h2",
                            "3. Against Five Physical Scanners",
                        ),
                        P(
                            :class => "bs-lede",
                            "Does a simulated scan agree with a real one?",
                        ),
                        p(
                            "A phantom is an object with known contents. We scanned a 33 cm phantom holding rods of ",
                            "calcium, iodine and water on five scanners from four manufacturers, at three doses and ",
                            "several tube voltages, and simulated the same scans. Each point below is one rod in one ",
                            "protocol. A perfect simulator would put every point on the zero line.",
                        ),
                        Div(
                            :style => "max-width:36rem;margin:0 auto 1.5rem",
                            bench_drawing(),
                        ),
                        Div(bland_altman()),
                        table(
                            [
                                "Scanner",
                                "Rods × protocols",
                                "Mean difference (HU)",
                                "95% limits of agreement (HU)",
                            ],
                            [
                                begin
                                    d = [y - x for (x, y) in pairs_of(s, "hu")]
                                    m, w = average(d), 1.96 * spread(d)
                                    [
                                        s,
                                        string(length(d)),
                                        signed(m),
                                        "$(signed(m - w)) to $(signed(m + w))",
                                    ]
                                end
                                for s in scanners
                            ],
                        ),
                        p(
                            "This picture is a Bland–Altman plot, the usual way to compare two methods of measurement. ",
                            "Most rods agree closely. The densest calcium and iodine rods read higher in the simulated ",
                            "Flash and Canon scans, and the cause is not yet known.",
                        ),
                        p(
                            "The next table divides each simulated value by the physical one. A value of 1.00 is perfect.",
                        ),
                        table(
                            [
                                "Scanner",
                                "Dose",
                                "Noise",
                                "Sharpness (MTF50)",
                                "Noise texture",
                            ],
                            [
                                [
                                    s,
                                    (
                                        ratio(s, m)
                                        for m in (
                                            "ctdivol",
                                            "sigma",
                                            "mtf50",
                                            "nps_centroid",
                                        )
                                    )...
                                ]
                                for s in scanners
                            ],
                        ),
                        p(
                            b("Reported, not graded. "),
                            "These scans were compared before any limit was agreed, so calling them a pass would be ",
                            "unfair. Simulated noise is too low at medium and high dose on every scanner. One smoothing filter ",
                            "per scanner was chosen from the sharpness and noise texture of a single scan, so those two ",
                            "columns include one calibrated scan each. The full study is Black et al., “Multi-Vendor ",
                            "Validation of an Open-Source CT Simulator for Virtual Imaging Trials,” arXiv preprint ",
                            "(identifier to be added when it is posted).",
                        ),
                        H2(:id => "use", :class => "bs-h2", "What It Could Be Used For"),
                        p(
                            "The FDA judges a tool for one stated purpose, called its context of use. This is a ",
                            "draft for discussion, limited to what the evidence above covers:",
                        ),
                        Blockquote(
                            :class => "bs-prose",
                            "BasisSimulator.jl is a non-clinical assessment model that predicts the CT numbers of ",
                            "phantoms with known composition, scanned in axial mode at 80 to 140 kVp and about 3 to ",
                            "20 mGy on the scanner models listed above. It is meant to help evaluate CT image ",
                            "reconstruction and processing software alongside bench tests. It does not predict ",
                            "diagnostic performance in patients.",
                        ),
                        H2(
                            :id => "coverage",
                            :class => "bs-h2",
                            "What Is Covered and What Is Not",
                        ),
                        table(
                            ["FDA evidence category", "Here"],
                            [
                                [
                                    "1. Code verification",
                                    "V2 to V7, and the package's own test suite",
                                ],
                                [
                                    "2. Model calibration",
                                    "C1, and one smoothing filter per scanner",
                                ],
                                [
                                    "3. Bench test validation",
                                    "Five scanners, one phantom. No limits agreed in advance yet",
                                ],
                                ["4. In vivo validation", "None yet"],
                                ["5. Population-based validation", "None yet"],
                                ["6. Emergent behavior", "E1"],
                                [
                                    "7. Model plausibility",
                                    "V1, and the sources of each scanner's values",
                                ],
                                [
                                    "8. Simulations of the use itself",
                                    "The guidance says this does not apply to a development tool",
                                ],
                            ],
                        ),
                        p(
                            b("Still missing: "),
                            "bench limits agreed before the scans, repeated physical scans to measure how much a scanner ",
                            "varies by itself, dose measured with an ion chamber, a second phantom, low-contrast ",
                            "detection, and how uncertainty in each scanner's values changes the result.",
                        ),
                        H2(:id => "repeat", :class => "bs-h2", "Run It Yourself"),
                        p(
                            "The tests need no special hardware and take about a minute and a half:",
                        ),
                        CodeBlock(
                            "julia --project=. credibility/run.jl";
                            language = "bash",
                        ),
                        p(
                            "The command writes the results this page is built from. It ends with an error if any test ",
                            "fails.",
                        ),
                    ),
                ),
            ),
        )
    end
end
