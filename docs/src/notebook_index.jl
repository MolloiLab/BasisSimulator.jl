# notebook_index.jl — the notebooks of the Examples gallery: their groups, their order and their titles.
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
        "detector-physics",
        "Detector Physics",
        "Geant4 Monte Carlo of the detectors and the scatter behind BasisSimulator's tables, each piece checked against documentation and the literature.",
        [
            "mc-01_cdte_slab_efficiency",
            "mc-02_benchmark_hajdok_swank",
            "mc-03_alpha_detector",
            "mc-04_siemens_force",
            "mc-05_siemens_flash",
            "mc-06_ge_revolution_apex",
            "mc-07_philips_brilliance_ict",
            "mc-08_canon_aquilion_one",
            "mc-09_scatter_water_cylinders",
            "mc-10_scatter_library",
            "mc-11_scatter_validation",
        ],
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
