# The clinical scanners are documented constants of the two scanner structs, and a variant of any
# scanner or protocol is the copy constructor: every parameter copied, the keywords given replaced.

# The fields that differ between two scanners of the same family
_differing(a, b) = [
    f
    for f in (fieldnames(ScannerGeometry)..., fieldnames(typeof(a))[2:end]...)
    if getproperty(a, f) != getproperty(b, f)
]

@testset "clinical scanners are constants of the scanner structs" begin
    for (s, family) in (
            (REVOLUTION_APEX, EICTScanner),
            (NAEOTOM_ALPHA, PCCTScanner),
            (SOMATOM_FORCE, EICTScanner),
            (SOMATOM_FORCE_B, EICTScanner),
            (SOMATOM_DEFINITION_FLASH, EICTScanner),
            (SOMATOM_DEFINITION_FLASH_B, EICTScanner),
            (BRILLIANCE_ICT, EICTScanner),
            (AQUILION_ONE, EICTScanner),
        )
        @test s isa family{Float64}
        # a copy with nothing replaced is the same scanner
        @test family(s) == s
        @test hash(family(s)) == hash(s)
    end

    # the values the documentation's notebooks use
    @test REVOLUTION_APEX.detector_material == :lumex &&
        REVOLUTION_APEX.detector_rows == 256 &&
        REVOLUTION_APEX.electronic_noise == 3500.0
    # the documented Alpha: pitch 0.37 × 0.40 mm at the isocentre, 1376 columns, 144 × 0.4 mm, 27 ns
    @test round(NAEOTOM_ALPHA.detector_col_size; digits = 2) == 0.37 &&
        round(NAEOTOM_ALPHA.detector_row_size; digits = 2) == 0.4
    @test NAEOTOM_ALPHA.detector_cols == 1376 &&
        NAEOTOM_ALPHA.detector_rows == 144 &&
        NAEOTOM_ALPHA.dead_time_ns == 27.0
    @test NAEOTOM_ALPHA_UHR.detector_rows == 120 &&
        NAEOTOM_ALPHA_UHR.detector_cols == 2752 &&
        NAEOTOM_ALPHA_UHR.binning_factor == 1
    @test round(NAEOTOM_ALPHA_UHR.detector_row_size * 120; digits = 1) == 23.9 &&
        NAEOTOM_ALPHA_UHR.energy_thresholds == [20.0]
    @test NAEOTOM_ALPHA.energy_thresholds == [20.0, 35.0, 55.0, 70.0] &&
        NAEOTOM_ALPHA.binning_factor == 2
    # a realistic unit
    @test NAEOTOM_ALPHA.gain_spread == 0.02 && NAEOTOM_ALPHA.threshold_spread_keV == 0.35
    # the same dexels
    @test NAEOTOM_ALPHA_UHR.gain_spread == NAEOTOM_ALPHA.gain_spread
    @test SOMATOM_FORCE.detector_material == :ufc && SOMATOM_FORCE.detector_cols == 920
    @test SOMATOM_DEFINITION_FLASH.detector_material == :ufc_flash &&
        SOMATOM_DEFINITION_FLASH.flat_filter_thickness == 8.4

    # each dual-source scanner's tube/detector B is its A with detector B's smaller field
    @test _differing(SOMATOM_FORCE, SOMATOM_FORCE_B) == [:detector_cols, :scan_diameter]
    @test SOMATOM_FORCE_B.detector_cols == 640 && SOMATOM_FORCE_B.scan_diameter == 355.0
    @test _differing(SOMATOM_DEFINITION_FLASH, SOMATOM_DEFINITION_FLASH_B) ==
        [:detector_cols, :scan_diameter]
    @test SOMATOM_DEFINITION_FLASH_B.detector_cols == 480 &&
        SOMATOM_DEFINITION_FLASH_B.scan_diameter == 334.0

    # the documented coverages: 80 mm of the iCT 256, 160 mm of the Aquilion ONE, each over 50 cm
    for (s, coverage) in ((BRILLIANCE_ICT, 80.0), (AQUILION_ONE, 160.0))
        @test s.detector_rows * s.detector_row_size ≈ coverage rtol = 1.0e-3
        half_fan = s.detector_cols * s.detector_col_size / s.source_to_isocenter / 2
        @test 2 * s.source_to_isocenter * sin(half_fan) ≈ 500.0 rtol = 0.02
        @test s.scan_diameter == 500.0 && s.detector_material == :ufc
    end
end

@testset "fitted flat filters give the measured half-value layers" begin
    # Added aluminium that halves the air kerma on the central ray. Measured, mm Al: Trattner et al.
    # 2017 (Brilliance iCT) and Ito et al. 2026 (Aquilion ONE PRISM).
    kerma(scanner, kVp, al_mm) = air_kerma_free_in_air(dose_source(
        scanner,
        CTProtocol(;
            kVp,
            mA = 100.0,
            views = 100,
            rotation_time = 0.5,
            collimation_mm = 5.0,
            additional_filters = [("Al", al_mm)],
        ),
    ))
    for (scanner, measured) in (
            (BRILLIANCE_ICT, ((80, 6.4), (100, 7.7), (120, 8.8))),
            (AQUILION_ONE, ((80, 6.0), (100, 7.4), (120, 8.5))),
        )
        for (kVp, hvl) in measured
            transmission(al_mm) = kerma(scanner, kVp, al_mm) / kerma(scanner, kVp, 0.0)
            @test transmission(hvl - 0.1) > 0.5 > transmission(hvl + 0.1)
        end
    end
end

@testset "scanner variants: the copy constructor" begin
    # one keyword replaces one parameter and nothing else
    v = EICTScanner(SOMATOM_FORCE; detector_rows = 48)
    @test v.detector_rows == 48 && _differing(SOMATOM_FORCE, v) == [:detector_rows]
    v = EICTScanner(REVOLUTION_APEX; electronic_noise = 0.0, bowtie_filter = :none)
    @test Set(_differing(REVOLUTION_APEX, v)) == Set([:electronic_noise, :bowtie_filter])
    # the constructor's checks run on the variant
    @test_throws ArgumentError EICTScanner(SOMATOM_FORCE; energy_thresholds = [20.0])
    @test_throws ErrorException EICTScanner(SOMATOM_FORCE; detector_shape = :sphere)

    # photon counting: the thresholds are the bins
    p = PCCTScanner(NAEOTOM_ALPHA; energy_thresholds = [20.0, 70.0])
    @test _differing(NAEOTOM_ALPHA, p) == [:energy_thresholds]
    p = PCCTScanner(NAEOTOM_ALPHA; binning_factor = 1)
    @test _differing(NAEOTOM_ALPHA, p) == [:binning_factor]
    @test_throws ErrorException PCCTScanner(NAEOTOM_ALPHA; noise_reduction = 2.0)

    # a variant never shares the thresholds with its original
    p = PCCTScanner(NAEOTOM_ALPHA)
    p.energy_thresholds[1] = 25.0
    @test NAEOTOM_ALPHA.energy_thresholds[1] == 20.0
end

@testset "protocol variants: the copy constructor" begin
    low = CTProtocol(
        kVp = 100,
        mA = 380.0,
        views = 1160,
        rotation_time = 0.5,
        collimation_mm = 4.8,
        additional_filters = [("Ti", 0.9)],
    )
    @test CTProtocol(low) == low && hash(CTProtocol(low)) == hash(low)
    high = CTProtocol(
        low;
        kVp = 140,
        mA = 190.0,
        additional_filters = [("Ti", 0.9), ("Sn", 0.6)],
    )
    @test high.kVp == 140 &&
        high.mA == 190.0 &&
        high.views == 1160 &&
        high.collimation_mm == 4.8
    @test high.additional_filters == [("Ti", 0.9), ("Sn", 0.6)] &&
        low.additional_filters == [("Ti", 0.9)]
    # a new mAs sets the current afresh; a variant keeps an axial scan axial
    @test CTProtocol(low; mAs = 100.0).mA == 200.0
    @test CTProtocol(low; rotation_time = 1.0).mA == 380.0 &&
        CTProtocol(low).pitch === nothing
    @test_throws ArgumentError CTProtocol(low; pitch = -1.0)
    # a variant never shares the added filters with its original
    copied = CTProtocol(low)
    push!(copied.additional_filters, ("Sn", 0.6))
    @test low.additional_filters == [("Ti", 0.9)]
end
