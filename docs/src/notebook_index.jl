# notebook_index.jl — the notebooks of the Examples gallery: their parts, groups, order and titles.
#
# The gallery (docs/src/routes/examples/index.jl) and every notebook's page
# (docs/src/components/NotebookPage.jl) both read this file, so a notebook has one title, and
# "Previous" and "Next" walk the gallery in the order it shows. The number comes from the file name.

"""The gallery's groups, in order: `(id, title, description, slugs)`."""
const NOTEBOOK_GROUPS = [
    (
        "getting-started",
        "Getting Started",
        "The API end to end, on one clinical scanner.",
        ["01_five_struct_api"],
    ),
    (
        "phantoms",
        "Phantoms & Anatomy",
        "Digital anatomy, custom materials, and mapping ground truth onto the reconstruction.",
        ["02_xcat_custom_materials", "05_xcat_grid_to_recon"],
    ),
    (
        "spectral",
        "Spectral & VMI",
        "Dual-kVp and photon-counting acquisitions through BS.vmi_pipeline, checked rod by rod against theory.",
        [
            "03_dual_kvp_switching_vmi",
            "04_pcct_vmi",
            "07_qrm_thorax_pure_material_vmi",
            "08_qrm_thorax_pure_material_pcct",
        ],
    ),
    (
        "scanners",
        "Scanner Models",
        "Dual-source Siemens systems with their own Monte Carlo detector tables, read out as mixed images and VMIs.",
        ["09_siemens_force_ufc_dual_source_vmi", "12_siemens_flash_ufc"],
    ),
    (
        "acquisition",
        "Acquisition, Artifacts & Validation",
        "Helical coverage, metal artifacts, and a head-to-head with CatSim.",
        ["11_helical_scanning", "10_titanium_implant", "06_catsim_vs_basissim"],
    ),
    (
        "monte-carlo-basics",
        "First Principles",
        "Geant4 on the simplest detectors: one slab followed photon by photon, then a published benchmark.",
        ["mc-01_cdte_slab_efficiency", "mc-02_benchmark_hajdok_swank"],
    ),
    (
        "detector-models",
        "Six Detectors",
        "One notebook per scanner: its dexels, grid and beam built from the documents, and the response table BasisSimulator reads.",
        [
            "mc-03_alpha_detector",
            "mc-04_siemens_force",
            "mc-05_siemens_flash",
            "mc-06_ge_revolution_apex",
            "mc-07_philips_brilliance_ict",
            "mc-08_canon_aquilion_one",
        ],
    ),
    (
        "patient-scatter",
        "Patient Scatter",
        "From a water cylinder to the kernel library BasisSimulator ships, tested on thoraxes it was not made from.",
        [
            "mc-09_scatter_water_cylinders",
            "mc-10_scatter_library",
            "mc-11_scatter_validation",
        ],
    ),
]

"""
The gallery's two parts, one per package: `(id, package, title, description, groups)`, with the ids of their groups.
"""
const NOTEBOOK_PARTS = [
    (
        "scans",
        "BasisSimulator.jl",
        ("Scans, ", "start to finish."),
        "Phantom, scan, reconstruction and spectral images on models of clinical scanners.",
        ["getting-started", "phantoms", "spectral", "scanners", "acquisition"],
    ),
    (
        "monte-carlo",
        "BasisMonteCarlo.jl",
        ("Detectors and scatter, ", "photon by photon."),
        "Geant4 models of the same six scanners. They make the detector tables and the scatter kernels that the scans above read.",
        ["monte-carlo-basics", "detector-models", "patient-scatter"],
    ),
]

"""Every notebook's title, by slug (`mc-<stem>`: a BasisMonteCarlo notebook)."""
const NOTEBOOK_TITLES = Dict(
    "01_five_struct_api" => "The Five-Struct API",
    "02_xcat_custom_materials" => "XCAT Anatomy + Custom Materials",
    "05_xcat_grid_to_recon" => "XCAT Grids and the Affine Round-Trip",
    "03_dual_kvp_switching_vmi" => "Dual-kVp Switching VMI",
    "04_pcct_vmi" => "Photon-Counting VMI",
    "07_qrm_thorax_pure_material_vmi" => "QRM Thorax: Pure-Material Dual-kVp VMI",
    "08_qrm_thorax_pure_material_pcct" => "QRM Thorax: Pure-Material Photon-Counting VMI",
    "09_siemens_force_ufc_dual_source_vmi" => "Siemens SOMATOM Force: Dual-Source VMI",
    "12_siemens_flash_ufc" => "Siemens SOMATOM Definition Flash",
    "11_helical_scanning" => "Helical Scanning",
    "10_titanium_implant" => "Titanium Implant Artifacts",
    "06_catsim_vs_basissim" => "CatSim vs BasisSimulator",
    "mc-01_cdte_slab_efficiency" =>
        "Detector Efficiency from First Principles: a CdTe Slab",
    "mc-02_benchmark_hajdok_swank" =>
        "Benchmark: the Swank Factor of Four Detector Materials",
    "mc-03_alpha_detector" => "The NAEOTOM Alpha Detector",
    "mc-04_siemens_force" => "The SOMATOM Force Detector",
    "mc-05_siemens_flash" => "The SOMATOM Definition Flash Detector",
    "mc-06_ge_revolution_apex" => "The GE Gemstone Detector: Revolution Apex",
    "mc-07_philips_brilliance_ict" => "The Philips Brilliance iCT Detector",
    "mc-08_canon_aquilion_one" => "The Canon Aquilion ONE Detector: GENESIS and PRISM",
    "mc-09_scatter_water_cylinders" => "Scatter in Water Cylinders",
    "mc-10_scatter_library" => "A Scatter Library over Patient Shape",
    "mc-11_scatter_validation" => "Validating the Scatter Library Beyond Water",
)

"""A notebook's title, or its file name in words when it has none here."""
notebook_title(slug) = get(
    NOTEBOOK_TITLES,
    slug,
    replace(slug, r"^(mc-)?\d+_" => "", "_" => " "),
)

"""The short names a notebook's page lists its series by."""
const NOTEBOOK_SHORT = Dict(
    "01_five_struct_api" => "Five-Struct API",
    "02_xcat_custom_materials" => "XCAT Materials",
    "05_xcat_grid_to_recon" => "XCAT Grids",
    "03_dual_kvp_switching_vmi" => "Dual-kVp",
    "04_pcct_vmi" => "Photon Counting",
    "07_qrm_thorax_pure_material_vmi" => "QRM Dual-kVp",
    "08_qrm_thorax_pure_material_pcct" => "QRM Photon Counting",
    "09_siemens_force_ufc_dual_source_vmi" => "SOMATOM Force",
    "12_siemens_flash_ufc" => "Definition Flash",
    "11_helical_scanning" => "Helical",
    "10_titanium_implant" => "Titanium",
    "06_catsim_vs_basissim" => "CatSim",
    "mc-01_cdte_slab_efficiency" => "CdTe Slab",
    "mc-02_benchmark_hajdok_swank" => "Swank Benchmark",
    "mc-03_alpha_detector" => "NAEOTOM Alpha",
    "mc-04_siemens_force" => "SOMATOM Force",
    "mc-05_siemens_flash" => "Definition Flash",
    "mc-06_ge_revolution_apex" => "Revolution Apex",
    "mc-07_philips_brilliance_ict" => "Brilliance iCT",
    "mc-08_canon_aquilion_one" => "Aquilion ONE",
    "mc-09_scatter_water_cylinders" => "Water Cylinders",
    "mc-10_scatter_library" => "Kernel Library",
    "mc-11_scatter_validation" => "Validation",
)

"""A notebook's short name, or its title."""
notebook_short(slug) = get(NOTEBOOK_SHORT, slug, notebook_title(slug))

"""A notebook's number: `01`, or `MC 04` for a BasisMonteCarlo notebook."""
notebook_number(slug) = startswith(slug, "mc-") ?
    "MC " * first(split(chopprefix(slug, "mc-"), "_")) :
    String(first(split(slug, "_")))

"""`slugs` in the gallery's order; those in no group come last."""
function in_gallery_order(slugs)
    order = [s for g in NOTEBOOK_GROUPS for s in g[4]]
    return sort(
        collect(slugs);
        by = s -> (something(findfirst(==(s), order), typemax(Int)), s),
    )
end
