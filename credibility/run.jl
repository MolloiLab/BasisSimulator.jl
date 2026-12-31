# Run every credibility test and write `results.toml`, which the documentation's page is built from.
#
#     julia --project=<an environment with BasisSimulator> credibility/run.jl
#
# Exits with 1 when any test fails its limit; the failure is written to the file like any result.

include("tests.jl")

using Dates
using TOML

function main()
    results = map(TESTS) do t
        seconds = @elapsed found = t.run()
        passed = found.value <= t.limit
        println(
            rpad(t.id, 4),
            rpad(t.title, 36),
            passed ? "pass  " : "FAIL  ",
            "$(round(found.value; sigdigits = 3)) $(t.unit) (limit $(t.limit)), ",
            "$(round(seconds; digits = 1)) s",
        )
        Dict(
            "id" => t.id,
            "value" => found.value,
            "passed" => passed,
            "series" => [Dict(string(k) => v for (k, v) in pairs(s)) for s in found.series],
        )
    end
    open(joinpath(@__DIR__, "results.toml"), "w") do io
        TOML.print(
            io,
            Dict(
                "run" => Dict(
                    "date" => string(today()),
                    "basissimulator" => string(pkgversion(BasisSimulator)),
                    "julia" => string(VERSION),
                    "system" => "$(Sys.KERNEL) $(Sys.ARCH)",
                ),
                "results" => results,
            );
            sorted = true,
        )
    end
    failed = count(r -> !r["passed"], results)
    println("$(length(results) - failed) of $(length(results)) passed")
    return failed == 0 ? 0 : 1
end

exit(main())
