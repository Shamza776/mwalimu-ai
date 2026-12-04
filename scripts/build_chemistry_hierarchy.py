
import json
from pathlib import Path
from collections import Counter

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "processed" / "chemistry"

SOURCE_FILE = DATA / "chemistry_classified.jsonl"
CLASSIFICATION_FILE = DATA / "chemistry_heading_classification.jsonl"
OUTPUT_FILE = DATA / "chemistry_hierarchical_blocks.jsonl"
REVIEW_FILE = DATA / "hierarchy_review.txt"


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path}, line {line_number}: {exc}"
                    )
    return records



# Explicit corrections based on our manual inspection.
ROLE_OVERRIDES = {
    # Form 1
    "block_000229": "topic",       # CLASSIFICATION OF SUBSTANCES
    "block_000310": "topic",       # METHODS OF SEPARATING MIXTURES
    "block_000556": "topic",       # AIR OXYGEN AND COMBUSTION
    "block_000557": "subtopic",    # A. THE ATMOSPHERE
    "block_000687": "subtopic",    # B. OXYGEN
    "block_001023": "topic",       # WATER AND HYDROGEN
    "block_001024": "subtopic",    # A. WATER
    "block_001123": "section",     # REACTION OF WATER WITH METALS (under A. Water)
    "block_001237": "subtopic",    # HYDROGEN (B. Hydrogen under Water and Hydrogen)
    "block_001438": "topic",       # ACIDS, BASES AND INDICATORS
    "block_001439": "subtopic",    # INTRODUCTION TO ACIDS, BASES AND INDICATORS

    # Form 2
    "block_001627": "topic",       # INTRODUCTION TO ELECTROLYSIS (ELECTROLYTIC CELL)
    "block_001734": "topic",       # CHEMICAL BONDING AND STRUCTURE
    "block_002130": "subtopic",    # B. CHEMICAL STRUCTURE
    "block_002401": "subtopic",    # C. PERIODICITY OF BONDING AND STRUCTURE
    "block_004192": "topic",       # INTRODUCTION TO SALTS

    # Chemical Structure (002130) sections. Source repeats "b)".
    "block_002134": "section",     # (i)Simple molecular structure
    "block_002219": "section",     # (ii) Giant structure
    "block_002225": "section",     # a) giant covalent/atomic structure
    "block_002306": "section",     # b) giant ionic structure
    "block_002329": "section",     # b) giant metallic structure
    "block_001735": "subtopic",
    "block_001744": "section",
    "block_001991": "section",
    "block_002069": "section",

    # These A/B/C headings are sibling topic-level entries.
    "block_002644": "topic",
    "block_002881": "topic",
    "block_003169": "topic",

    # Chemistry of Carbon is a composite topic heading.
    "block_003558": "topic",
    "block_003607": "subtopic",

    # Form 3
    "block_004528": "topic",       # CHEMISTRY OF CARBON
    "block_004529": "subtopic",    # CHEMISTRY OF CARBON / A: CARBON (kept as its own record)
    "block_004578": "subtopic",    # B: COMPOUNDS OF CARBON
    "block_005163": "topic",       # CHEMISTRY OF CHLORINE
    "block_005164": "subtopic",    # A. CHLORINE
    "block_005389": "subtopic",    # B: THE HALOGENS
    "block_005487": "subtopic",    # C. HYDROGEN CHLORIDE
    "block_005638": "subtopic",    # D: CHLORIDE (Cl-) SALTS
    "block_005934": "topic",       # CHEMISTRY OF NITROGEN
    "block_005935": "subtopic",    # A. NITROGEN
    "block_005976": "subtopic",    # B. OXIDES OF NITROGEN
    "block_006136": "subtopic",    # C. AMMONIA (NH3)
    "block_006537": "topic",       # CHEMISTRY OF SULPHUR
    "block_006538": "subtopic",    # A. SULPHUR (S)
    "block_006669": "subtopic",    # B. COMPOUNDS OF SULPHUR
    "block_007570": "topic",       # ORGANIC CHEMISTRY 1 & 2
    "block_007579": "subtopic",    # A. HYDROCARBONS (HCs)
    "block_009979": "topic",       # THE MOLE

    # The Mole: source-lettered subtopics (source repeats "(c)" for
    # Volumetric analysis; label preserved, not renumbered).
    "block_009980": "subtopic",    # (a)Gas laws
    "block_010180": "subtopic",    # (b)Introduction to the mole, molar masses and RAMs
    "block_010307": "subtopic",    # (c)Empirical and molecular formula
    "block_010509": "subtopic",    # (d)Molar gas volume
    "block_010566": "subtopic",    # (e)Gravimetric analysis (not bold in source)
    "block_010605": "subtopic",    # (f)Gay Lussac's law
    "block_010652": "subtopic",    # (g) Ionic equations
    "block_010663": "section",     # (a)Precipitation of an insoluble salt
    "block_010692": "section",     # (b)Neutralization
    "block_010723": "subtopic",    # (h)Molar solutions
    "block_010896": "subtopic",    # (c)Volumetric analysis/Titration
    "block_011029": "section",     # (a)Sample Titration Practice 1 (Simple Titration)
    "block_011052": "section",     # (b)Sample Titration Practice 2 (Redox Titration)
    "block_011108": "section",     # (c)Sample Titration Practice 3 (Back titration)
    "block_011175": "section",     # (d)Sample titration practice 4 (Multiple titration)
    "block_011274": "section",     # Practice example 5.(Determining equation for a reaction)
    "block_011287": "section",     # Theoretical Practice examples

    # Nitrogen: A. Nitrogen sections (source repeats "c)").
    "block_005936": "section",     # a) Occurrence
    "block_005939": "section",     # b) Isolation of nitrogen from the air
    "block_005950": "section",     # c) Nitrogen from fractional distillation of air
    "block_005959": "section",     # c) School laboratory preparation of Nitrogen
    "block_005961": "section",     # d.Properties of Nitrogen gas(Questions)
    # B. Oxides of Nitrogen (source repeats "ii)").
    "block_005981": "section",     # i) Nitrogen (I) oxide(N2O)
    "block_006022": "section",     # ii) Nitrogen (II) oxide (NO)
    "block_006065": "section",     # ii) Nitrogen (IV) oxide (NO2)
    # C. Ammonia (no "c)" heading in source).
    "block_006138": "section",     # a) Occurrence
    "block_006141": "section",     # b)Preparation
    "block_006254": "section",     # d).Manufacture of Ammonia /Haber process
    "block_006276": "section",     # e) Nitric(V)acid (HNO3)

    # Sulphur: A. Sulphur sections.
    "block_006540": "section",     # A. Occurrence.
    "block_006545": "section",     # B. Extraction of Sulphur from Fraschs process
    "block_006556": "section",     # C. Allotropes of Sulphur.
    "block_006567": "section",     # D. Heating Sulphur.
    "block_006578": "section",     # E. Physical and Chemical properties of Sulphur
    "block_006635": "section",     # 6. Revision Practice (kept inside A. Sulphur)
    # B. Compounds of Sulphur.
    "block_006676": "section",     # (i) Sulphur(IV)oxide(SO2)
    "block_006877": "section",     # (ii) Sulphur(VI)oxide(SO3)
    "block_006904": "section",     # (iii) Sulphuric(VI)acid(H2SO4)
    "block_007211": "section",     # (iv) Hydrogen sulphide(H2S)
    "block_007371": "section",     # (v)Sulphate (VI) and Sulphate(IV) salts

    # Organic: hydrocarbon families, alkanol intro, polymer types.
    "block_007585": "section",     # (i) Alkanes
    "block_007842": "section",     # (ii) Alkenes
    "block_008508": "section",     # (iii) Alkynes
    "block_008692": "section",     # (A) INTRODUCTION. (Alkanols)
    "block_009535": "section",     # (a)addition polymerization
    "block_009769": "section",     # (b)Condensation polymerization

    # Alkanols: sections beneath inferred parent block_008691.
    "block_008702": "section",
    "block_008750": "section",
    "block_008776": "section",
    "block_009017": "section",

    # Alkanoic acids: sections beneath inferred parent block_009024.
    "block_009037": "section",
    "block_009073": "section",
    "block_009118": "section",

    # Organic Chemistry sibling subtopics.
    "block_009266": "subtopic",
    "block_009273": "section",
    "block_009325": "section",
    "block_009500": "subtopic",

    # Form 4
    "block_011407": "topic",       # ACIDS, BASES AND SALTS
    "block_011408": "subtopic",    # A. ACIDS AND BASES
    "block_013064": "topic",       # CHEMISTRY OF METALS

    # Form 4: Chemistry of Metals sections.
    "block_013074": "section",
    "block_013277": "section",
    "block_013343": "section",
    "block_013403": "section",
    "block_013523": "section",

    # Electrochemistry sections.
    "block_013737": "section",
    "block_013952": "section",
    "block_014162": "section",

    # Radioactivity subtopics.
    "block_014750": "subtopic",
    "block_014882": "subtopic",
    "block_014907": "subtopic",
    "block_014975": "subtopic",
    "block_014991": "subtopic",
    "block_015008": "subtopic",

    # Kinetics and equilibrium: topic-level entries for now.
    "block_015177": "topic",
    "block_015638": "topic",

    # ---- Batch: remaining Chemistry headings (approved recommended set:
    # HIGH+MEDIUM proposals with manual Thermochemistry, Equilibria and
    # Zinc/Lead fixes; LOW items and question/answer parts dropped). ----
    "block_000002": "topic",       # Introduction to chemistry
    "block_000016": "subtopic",    # (b) Separation of mixture
    "block_000022": "subtopic",    # (c) Metals and non-metals
    "block_000025": "subtopic",    # (d) Conductors and non-conductors
    "block_000028": "subtopic",    # (e) Drugs
    "block_000121": "subtopic",    # (b)Apparatus for measuring mass
    "block_000126": "subtopic",    # (c)Apparatus for measuring temperature
    "block_000132": "subtopic",    # (d)Apparatus for measuring time
    "block_000135": "subtopic",    # (e) Apparatus for scooping
    "block_000141": "subtopic",    # (f) Apparatus for putting liquids/solid for heating
    "block_000161": "subtopic",    # (g) Apparatus for holding unstable apparatus
    "block_000180": "subtopic",    # (h) Apparatus for holding/directing liquid solutions/funnels
    "block_000197": "subtopic",    # (h) Apparatus for heating/Burners
    "block_000234": "subtopic",    # (a)Solutions/solid-liquid dissolved mixture
    "block_000306": "subtopic",    # (d)Solid-solid mixtures/Alloys
    "block_000312": "subtopic",    # (a) Decantation
    "block_000321": "subtopic",    # (b)Filtration
    "block_000333": "subtopic",    # (c)Evaporation
    "block_000365": "subtopic",    # (d) Distillation
    "block_000397": "subtopic",    # e)Fractional distillation
    "block_000431": "subtopic",    # (f)Separation of immiscibles (separating funnel)
    "block_000449": "subtopic",    # (g)Sublimation/deposition
    "block_000479": "subtopic",    # (h)Chromatography
    "block_000507": "subtopic",    # (i) Solvent extraction
    "block_000515": "subtopic",    # (j) Crystallization
    "block_000601": "section",     # (i) glass/cotton wool
    "block_000603": "section",     # (ii) Passing air through the glass tube repeatedly
    "block_000605": "section",     # (iii) Passing air through the glass tube slowly
    "block_000615": "subsection",  # (i) Active part of air
    "block_000618": "subsection",  # (ii) Inactive part of air
    "block_000688": "section",     # a) Occurrence.
    "block_000692": "section",     # b) School laboratory preparation.
    "block_000730": "subsection",  # (i) Into the flask containing sodium peroxide
    "block_000732": "subsection",  # (ii) Phenolphththalein
    "block_000754": "section",     # (c)Uses of Oxygen
    "block_000764": "section",     # (d) Chemical properties of Oxygen /combustion.
    "block_000773": "subsection",  # (i)Reaction of metals with Oxygen/air
    "block_001125": "subsection",  # (a)Reaction of sodium/ potassium with cold water
    "block_001146": "subsection",  # (b)Reaction of Lithium/ Calcium with cold water
    "block_001164": "subsection",  # (c) Reaction of Magnesium/Zinc/ Iron with Steam
    "block_001286": "section",     # (a)Physical properties (Hydrogen)
    "block_001290": "section",     # (b)Chemical properties (Hydrogen)
    "block_001517": "section",     # (a)Physical properties of acids
    "block_001524": "section",     # (b)Chemical properties of acids
    "block_001718": "subtopic",    # (a)Extraction of reactive metals from their ores
    "block_001720": "subtopic",    # (b)Purifying copper after extraction
    "block_001724": "subtopic",    # (c)Electroplating
    "block_002175": "subsection",  # (c)Insoluble in water/soluble in organic solvents
    "block_002177": "subsection",  # d) Poor conductors of heat and electricity
    "block_002259": "subsection",  # a) High melting/boiling point. (diamond)
    "block_002262": "subsection",  # b) High density.
    "block_002267": "subsection",  # c) Poor conductor of electricity.
    "block_002269": "subsection",  # d) Insoluble in water.
    "block_002326": "subsection",  # c)Soluble in water (ionic)
    "block_002353": "subsection",  # b) Good electrical and thermal conductor
    "block_002366": "subsection",  # c) Insoluble in water (metallic)
    "block_002380": "subsection",  # d) Shiny metallic-lustre
    "block_002385": "subsection",  # e) Ductile and malleable
    "block_002392": "subsection",  # g) Form alloys
    "block_002536": "section",     # c) Periodicity of the Chlorides of elements
    "block_003560": "subtopic",    # (a)Occurrence (Carbon, F2)
    "block_003565": "subtopic",    # (b)Allotropes of Carbon (F2)
    "block_003574": "section",     # I. Burning
    "block_003587": "section",     # II. Reducing agent
    "block_003613": "section",     # (i) Carbon(IV)Oxide (CO2) (not bold)
    "block_003614": "subsection",  # (a)Occurrence
    "block_003618": "subsection",  # (b)School Laboratory preparation
    "block_003620": "subsection",  # (c)Properties of carbon(IV)oxide gas(Questions)
    "block_003704": "section",     # (ii) Carbon (II) Oxide (CO)
    "block_003705": "subsection",  # (a)Occurrence
    "block_003707": "subsection",  # (b)School Laboratory preparation
    "block_003709": "subsection",  # (c)Properties of Carbon (II) Oxide(Questions)
    "block_003873": "subsection",  # (b)Using Barium(II)nitrate(V)/ Barium(II)chloride
    "block_004246": "subtopic",    # (ii)Reaction of an insoluble base with an acid
    "block_004271": "subtopic",    # (iv) neutralization/reaction of soluble base/alkali
    "block_004279": "subtopic",    # (iv) Direct synthesis/combination.
    "block_004531": "section",     # (a)Occurrence (Carbon, F3)
    "block_004536": "section",     # (b)Allotropes of Carbon (F3)
    "block_004545": "subsection",  # I. Burning
    "block_004558": "subsection",  # II. Reducing agent
    "block_004584": "section",     # (i) Carbon(IV)Oxide (CO2) (not bold)
    "block_004585": "subsection",  # (a)Occurrence
    "block_004589": "subsection",  # (b)School Laboratory preparation
    "block_004591": "subsection",  # (c)Properties of carbon(IV)oxide gas(Questions)
    "block_004675": "section",     # (ii) Carbon (II) Oxide (CO)
    "block_004676": "subsection",  # (a)Occurrence
    "block_004678": "subsection",  # (b)School Laboratory preparation
    "block_004680": "subsection",  # (c)Properties of Carbon (II) Oxide(Questions)
    "block_004844": "subsection",  # (b)Using Barium(II)nitrate(V)/ Barium(II)chloride
    "block_005176": "section",     # c) Properties of chlorine. (Questions)
    "block_005596": "section",     # (k) Manufacture of Hydrochloric acid.
    "block_005597": "subsection",  # (i) Raw Materials
    "block_005607": "subsection",  # (ii)Chemical processes.
    "block_005621": "subsection",  # (iii)Uses of Hydrochloric Acid
    "block_005628": "subsection",  # (ii)Environmental effects of manufacturing HCl
    "block_005679": "subsection",  # (i)Using aqueous Lead (II) nitrate(V)
    "block_005982": "subsection",  # a) Occurrence (N2O)
    "block_005984": "subsection",  # b)Preparation
    "block_005986": "subsection",  # c) Properties of nitrogen (I) oxide (Questions)
    "block_006023": "subsection",  # a) Occurrence (NO)
    "block_006025": "subsection",  # b)Preparation
    "block_006027": "subsection",  # c) Properties of nitrogen (II) oxide (Questions)
    "block_006066": "subsection",  # a) Occurrence (NO2)
    "block_006070": "subsection",  # b)Preparation
    "block_006072": "subsection",  # c) Properties of nitrogen (IV)oxide (Questions)
    "block_006148": "subsection",  # b)Method 2
    "block_006256": "subsection",  # (i)Raw materials (Haber)
    "block_006264": "subsection",  # (ii)Chemical process
    "block_006277": "subsection",  # a)Introduction. (Nitric acid)
    "block_006279": "subsection",  # b) School laboratory preparation
    "block_006281": "subsection",  # (c)Properties of Concentrated Nitric (V)acid
    "block_006334": "subsection",  # (d)Properties of Dilute Nitric (V)acid
    "block_006383": "subsection",  # (e)Industrial manufacture of Nitric (V) acid
    "block_006677": "subsection",  # (a) Occurrence (SO2)
    "block_006679": "subsection",  # (b) School laboratory preparation
    "block_006683": "subsection",  # (c)Properties of Sulphur(IV)oxide(Questions)
    "block_006878": "subsection",  # (a) Occurrence (SO3)
    "block_006880": "subsection",  # (b) Preparation
    "block_006902": "subsection",  # (c) Uses of sulphur(VI)oxide
    "block_006905": "subsection",  # (a) Occurrence (H2SO4)
    "block_006911": "subsection",  # (b)The Contact process
    "block_007111": "subsection",  # (d) Properties of dilute sulphuric(VI)acid.
    "block_007212": "subsection",  # (a) Occurrence (H2S)
    "block_007215": "subsection",  # (b) Preparation
    "block_007217": "subsection",  # (c) Properties of Hydrogen sulphide(Questions)
    "block_007424": "subsection",  # (a)Using Lead(II)nitrate(V)
    "block_007443": "subsection",  # (b)Using Barium(II)nitrate(V)/ Barium(II)chloride
    "block_007586": "subsection",  # (a)Nomenclature/Naming (alkanes)
    "block_007611": "subsection",  # (b)Isomers of alkanes
    "block_007707": "subsection",  # (c)Occurrence and extraction
    "block_007715": "subsection",  # (d)School laboratory preparation of alkanes
    "block_007739": "subsection",  # (d)Properties of alkanes
    "block_007843": "subsection",  # (a)Nomenclature/Naming (alkenes)
    "block_007863": "subsection",  # (b)Isomers of alkenes
    "block_007937": "subsection",  # (c)Occurrence and extraction
    "block_008509": "subsection",  # (a)Nomenclature/Naming (alkynes)
    "block_008529": "subsection",  # (b)Isomers of alkynes
    "block_008548": "subsection",  # (c)Preparation of Alkynes.
    "block_008552": "subsection",  # (d)Properties of alkynes
    "block_008785": "subsection",  # (c)Effects on litmus paper
    "block_008794": "subsection",  # (d)Solubility in water.
    "block_008805": "subsection",  # e)Melting/boiling point.
    "block_008814": "subsection",  # f)Density
    "block_008819": "subsection",  # g)Burning
    "block_008839": "subsection",  # (h)Formation of alkoxides
    "block_008877": "subsection",  # (i)Formation of Esters/Esterification
    "block_008921": "subsection",  # (j)Oxidation
    "block_008947": "subsection",  # (k)Hydrolysis /Hydration and Dehydration
    "block_008976": "subsection",  # (l)Similarities of alkanols with Hydrocarbons
    "block_009119": "subsection",  # I.Physical properties of alkanoic acids
    "block_011602": "section",     # (b) Lead (II)oxide and Lead(II) hydroxide
    "block_011631": "section",     # (c)Aluminium(III)oxide and hydroxide
    "block_011718": "subsection",  # (ii)Reaction of an insoluble base with an acid
    "block_011731": "subsection",  # (iii)reaction of carbonate/hydrogen carbonate
    "block_011743": "subsection",  # (iv)neutralization/reaction of soluble base
    "block_011751": "subsection",  # (iv)direct synthesis/combination.
    "block_013065": "section",     # a)Introduction to metals (sibling of 1.SODIUM etc.)
    "block_013087": "subsection",  # II. Chemical processes
    "block_013122": "subsection",  # III.Uses of sodium hydroxide
    "block_013141": "subsection",  # II. Chemical processes.
    "block_013168": "subsection",  # IV. Uses of sodium.
    "block_013176": "subsection",  # V. Environmental effects of Downs cell.
    "block_013183": "subsection",  # VI. Test for presence of Na.
    "block_013278": "subsection",  # a)Natural occurrence (Al)
    "block_013284": "subsection",  # b)Extraction of aluminium from Bauxite
    "block_013309": "subsection",  # d)Uses of aluminium
    "block_013315": "subsection",  # e) Environmental effects (Al)
    "block_013318": "subsection",  # f) Test for presence of Al3+
    "block_013344": "subsection",  # a)Natural occurrence (Fe)
    "block_013350": "subsection",  # a)Raw materials:
    "block_013356": "subsection",  # b)Chemical processes:
    "block_013384": "subsection",  # (c)Uses of Iron
    "block_013390": "subsection",  # e) Environmental effects (Fe)
    "block_013395": "subsection",  # f) Test for the presence of Iron
    "block_013404": "subsection",  # a)Natural occurrence (Cu)
    "block_013409": "subsection",  # b)Extraction of copper from copper pyrites.
    "block_013429": "subsection",  # (c)Flow chart summary of extraction of copper
    "block_013431": "subsection",  # d) Uses of copper
    "block_013440": "subsection",  # e) Environmental effects (Cu)
    "block_013444": "subsection",  # f) Test for the presence of copper in an ore
    "block_013453": "subsection",  # g)Sample questions
    "block_013455": "section",     # 5.ZINC and LEAD (real source heading, not bold)
    "block_013456": "subsection",  # a)Natural occurrence (Zn/Pb)
    "block_013461": "subsection",  # b)Extraction of Zinc/Lead from Calamine, Zinc blende, Galena
    "block_013494": "subsection",  # e) Uses of Lead
    "block_013499": "subsection",  # f) Uses of Zinc
    "block_013504": "subsection",  # g) Environmental effects of extracting Zinc and Lead
    "block_013510": "subsection",  # h) Test for presence of Zinc/ Lead.
    "block_013524": "subsection",  # a) Summary methods of extracting metal
    "block_013530": "subsection",  # d) Physical properties of metal.
    "block_013998": "subsection",  # (i)Zn/Cu cell
    "block_014008": "subsection",  # (ii)Mg/Cu cell
    "block_014018": "subsection",  # (iii)Fe/Cu cell
    "block_014028": "subsection",  # (iv)Ag/Cu cell
    "block_014276": "subsection",  # (i)Electrolysis of acidified water
    "block_014300": "subsection",  # (ii)Electrolysis of Magnesium sulphate(VI) solution
    "block_014763": "section",     # (i)alpha particle decay
    "block_014783": "section",     # (ii)Beta particle decay
    "block_014811": "section",     # (iii)Gamma particle decay
    "block_014886": "section",     # a)Nuclear fission
    "block_014897": "section",     # b) Nuclear fusion
    "block_014995": "section",     # b) Agriculture:
    "block_014997": "section",     # c) Food preservation:
    "block_014999": "section",     # d) Chemistry:
    "block_015003": "section",     # e) Dating rocks/fossils:
    "block_015193": "subtopic",    # (a)The collision theory
    "block_015205": "subtopic",    # (b)The Activation Energy(Ea) theory
    "block_015376": "subtopic",    # b)Influence of pressure on rate of reaction
    "block_015390": "subtopic",    # c)Influence of temperature on rate of reaction
    "block_015499": "subtopic",    # d)Influence of surface area on rate of reaction
    "block_015581": "subtopic",    # e) Influence of catalyst on rate of reaction
    "block_015593": "section",     # (a)The contact process
    "block_015597": "section",     # (b)Ostwalds process
    "block_015600": "section",     # (c)Haber process
    "block_015603": "section",     # (d)Hydrogenation/Hardening of oil to fat
    "block_015606": "section",     # (e)Decomposition of hydrogen peroxide
    "block_015610": "section",     # (f)Reaction of metals with dilute sulphuric(VI)acid
    "block_015614": "section",     # (g) Substitution reactions
    "block_015617": "section",     # (h)Photosynthesis
    "block_015620": "section",     # (i)Photography
    "block_015650": "subtopic",    # (a)Reversible physical changes (not bold)
    "block_015655": "section",     # (i) colour change on heating and cooling
    "block_015662": "section",     # (ii)Sublimation
    "block_015671": "section",     # (iii)Melting/ freezing and boiling/condensation
    "block_015678": "subtopic",    # (b)Reversible chemical changes
    "block_015706": "subtopic",    # (c)Dynamic equilibria
    "block_015725": "section",     # (a)Influence of concentration on dynamic equilibrium
    "block_015802": "section",     # (b)Influence of Pressure on dynamic equilibrium
    "block_015806": "subsection",  # (i)NO2/N2O4 mixture
    "block_015814": "subsection",  # (ii)Iodine vapour-Hydrogen/Hydrogen Iodide mixture
    "block_015821": "subsection",  # (iii)Haber process.
    "block_015832": "subsection",  # (iv)Contact process.
    "block_015840": "subsection",  # (v)Ostwalds process.
    "block_015856": "section",     # (c)Influence of Temperature on dynamic equilibrium
    "block_015862": "subsection",  # (i)NO2/N2O4 mixture
    "block_015871": "section",     # (c)Influence of Catalyst on dynamic equilibrium
    "block_015952": "topic",       # THERMOCHEMISTRY (ends revision section 015913)
    "block_015953": "subtopic",    # 1.Introduction to Energy changes
    "block_015965": "subtopic",    # 2.Exothermic and endothermic processes/reactions
    "block_016026": "subtopic",    # 3.Energy changes in physical processes
    "block_016084": "subtopic",    # 4.Energy changes in chemical processes
    "block_016093": "section",     # (a)Standard enthalpy/heat of reaction
    "block_016146": "section",     # (b)Standard enthalpy/heat of combustion
    "block_016215": "section",     # (c)Standard enthalpy/heat of displacement
    "block_016335": "section",     # (c)Standard enthalpy/heat of neutralization
    "block_016444": "section",     # (d)Standard enthalpy/heat of solution
    "block_016532": "section",     # (e)Standard enthalpy/heat of formation
    "block_016627": "subsection",  # a)Practical example 1
    "block_016677": "subsection",  # b)Practical example II

    # ---- Cleanup: missed non-bold headings and runs > 250 blocks ----
    # Form 1: Bunsen burner (under (h) Apparatus for heating/Burners)
    "block_000203": "section",     # (a)Diagram of a Bunsen burner
    "block_000213": "section",     # (b)Procedure for lighting/igniting a Bunsen burner
    "block_000219": "section",     # (c)Bunsen burner flames
    # Atomic structure (002646-002648 before these are a preview list)
    "block_002649": "subtopic",    # (i)Protons
    "block_002654": "subtopic",    # (ii)Electrons
    "block_002659": "subtopic",    # (iii)Neutrons
    # Periodicity: chemical families (source repeats "(c)")
    "block_003173": "subtopic",    # Group I elements: Alkali metals (not bold)
    "block_003267": "subtopic",    # Group II elements: Alkaline earth metals
    "block_003423": "subtopic",    # (c)Group VII elements: Halogens
    "block_003534": "subtopic",    # (c)Group VIII elements: Noble gases (not bold)
    # Carbon F2: compounds of carbon (source repeats "(iii)")
    "block_003799": "section",     # (iii)Carbonate(IV) and hydrogen carbonate(IV)
    "block_003863": "subsection",  # (a)Using Lead(II) nitrate(V) (not bold)
    "block_003937": "section",     # (iii) Sodium carbonate(IV) (Na2CO3)
    "block_003938": "subsection",  # (a)Extraction of sodium carbonate from soda ash
    "block_003952": "subsection",  # b)The Solvay process
    # Carbon F3: same structure as F2 (duplicated text)
    "block_004770": "section",     # (iii)Carbonate(IV) and hydrogen carbonate(IV)
    "block_004834": "subsection",  # (a)Using Lead(II) nitrate(V) (not bold)
    "block_004908": "section",     # (iii) Sodium carbonate(IV) (Na2CO3)
    "block_004909": "subsection",  # (a)Extraction of sodium carbonate from soda ash
    "block_004923": "subsection",  # b)The Solvay process
    # Sulphur allotropes
    "block_006563": "subsection",  # (i)Plastic sulphur- (not bold)
    "block_006565": "subsection",  # (ii)Colloidal sulphur- (not bold)
    # Alkenes (under (ii) Alkenes; source repeats "(d)")
    "block_007948": "subsection",  # (d)School laboratory preparation of alkenes
    "block_008000": "subsection",  # (e)Properties of alkenes (not bold)
    "block_008491": "subsection",  # (c)Test for the presence of C=C double bond
    "block_008503": "subsection",  # (d)Some uses of Alkenes
    # Form 4 Acids, Bases and Salts
    "block_011775": "section",     # (a)effect of heat on chlorides
    "block_011779": "section",     # (b)effect of heat on nitrate(V)
    "block_011796": "section",     # (c) effect of heat on nitrate(V) (source text)
    "block_011801": "section",     # (d) effect of heat on carbonates and hydrogen carbonates
    "block_011819": "section",     # (a)Reaction of cation with sodium/potassium hydroxide
    "block_011827": "section",     # (b)Reaction of cation with aqueous ammonia
    "block_011848": "section",     # (d)Reaction of cation with sulphate ions
    "block_011854": "section",     # (e)Reaction of cation with carbonate ions
    "block_011867": "section",     # (f) Reaction of cation with sulphide ions
    "block_012165": "section",     # (a)temporary hardness of water
    "block_012172": "section",     # (b)permanent hardness of water
    "block_012176": "subsection",  # (i)Boiling/heating.
    "block_012181": "subsection",  # (ii)Adding sodium carbonate/Washing soda.
    "block_012197": "subsection",  # (iii)Adding calcium hydroxide/Lime water
    "block_012202": "subsection",  # (iv)Adding aqueous ammonia
    "block_012207": "subsection",  # (v)Use of ion-exchange permutit
    "block_012224": "subsection",  # (vi)Deionization /demineralization
    # Electrochemistry: (iii) Electrolysis (flattened to subsection level)
    "block_014197": "subsection",  # a)Electrolysis of molten Lead(II)chloride
    "block_014210": "subsection",  # b)Electrolysis of molten Zinc bromide
    "block_014223": "subsection",  # c)Electrolysis of molten sodium chloride
    "block_014236": "subsection",  # d)Electrolysis of molten Aluminium (III)oxide
    "block_014250": "subsection",  # Position of cations and anions in the electrochemical series
    "block_014335": "subsection",  # Concentration of the electrolytes
    "block_014338": "subsection",  # (i)Electrolysis of dilute and concentrated NaCl
    "block_014388": "subsection",  # (ii)Electrolysis of dilute and concentrated HCl
    "block_014437": "subsection",  # Nature of electrodes used in the electrolytic cell
    "block_014440": "subsection",  # (i)Electrolysis of copper(II) sulphate(VI) solution
    "block_014497": "subsection",  # (a)Extraction of reactive metals from their ores.
    "block_014499": "subsection",  # (b)Purifying copper after extraction
    "block_014503": "subsection",  # (c)Electroplating
    "block_014662": "subsection",  # Verifying Faraday 1st law of electrolysis
    # Equilibria examples (not bold)
    "block_015675": "section",     # (iv)Dissolving/ crystallization/distillation
    "block_015681": "section",     # (i)Heating Hydrated salts/adding water
    "block_015695": "section",     # (ii)Chemical sublimation
}


# These candidates are chemical structures, formulas, or measurements,
# not document headings. Their source records remain in the output.
EXCLUDED_CANDIDATES = {
    "block_004198",
    "block_008238",
    "block_008252",
    "block_008741",
    "block_008748",
    "block_009060",
    "block_009063",
    "block_009067",
    "block_009296",
    "block_009298",
    "block_009300",
    "block_009908",
    "block_011670",
    "block_012022",
    "block_012045",
}


# Genuine headings not detected by the candidate-generation script.
INFERRED_HEADINGS = {
    "block_013732": {
        "role": "topic",
        "text": "ELECTROCHEMISTRY",
        "confidence": 0.95,
        "reason": "Verified parent heading from surrounding content",
    },

    "block_014749": {
        "role": "topic",
        "text": "RADIOACTIVITY",
        "confidence": 0.95,
        "reason": "Verified parent heading from surrounding content",
    },

    "block_008691": {
        "role": "subtopic",
        "text": "B. ALKANOLS",
        "confidence": 0.95,
        "reason": "Inferred parent heading from surrounding Alkanols sections",
    },

    "block_009024": {
        "role": "subtopic",
        "text": "B. ALKANOIC ACIDS",
        "confidence": 0.95,
        "reason": "Inferred parent heading from surrounding Alkanoic Acids sections",
    },

    "block_009025": {
        "role": "section",
        "text": "A. INTRODUCTION",
        "confidence": 0.90,
        "reason": "Introduction section under Alkanoic Acids",
    },
}


# Two source blocks forming one logical heading.
HEADING_CONTINUATIONS = {
    "block_015178": {
        "logical_heading_id": "heading_block_015177",
        "continues_block_id": "block_015177",
        "reason": "Subtitle belonging to the preceding heading",
    }
}



def main():
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(SOURCE_FILE)

    if not CLASSIFICATION_FILE.exists():
        raise FileNotFoundError(CLASSIFICATION_FILE)

    blocks = load_jsonl(SOURCE_FILE)
    classifications = load_jsonl(CLASSIFICATION_FILE)

    block_lookup = {
        record.get("block_id"): record
        for record in blocks
        if record.get("block_id")
    }

    classification_lookup = {
        record["source_block_id"]: record
        for record in classifications
        if record.get("source_block_id")
    }

    # A stack of the current structural context.
    current_form = None
    current_topic = None
    current_subtopic = None
    current_section = None
    current_subsection = None

    counts = Counter()
    review_items = []

    output_records = []

    for original in blocks:
        record = dict(original)
        block_id = record.get("block_id")

        # The document metadata record is not part of the hierarchy.
        if record.get("record_type") == "document_metadata":
            record["hierarchy_role"] = "document_metadata"
            record["unresolved_heading_role"] = None
            for field in ("parent_block_id", "topic_block_id",
                          "subtopic_block_id", "section_block_id",
                          "subsection_block_id",
                          "hierarchy_confidence", "hierarchy_reason",
                          "logical_heading_id"):
                record[field] = None
            counts[record["hierarchy_role"]] += 1
            output_records.append(record)
            continue

        # Preserve the original form assignment.
        form_level = record.get("form_level")

        # Start with the proposed heading classification.
        classification = classification_lookup.get(block_id, {})
        proposed_role = classification.get("proposed_role")

        role = proposed_role
        confidence = classification.get("confidence")
        reason = classification.get("reason", "")

        # Apply explicit exclusions and corrections.
        if block_id in EXCLUDED_CANDIDATES:
            role = None
            confidence = None
            reason = "Excluded false-positive heading candidate"

        elif block_id in ROLE_OVERRIDES:
            role = ROLE_OVERRIDES[block_id]
            confidence = 0.95
            reason = "Manually corrected using inspected document context"

        elif block_id in INFERRED_HEADINGS:
            inferred = INFERRED_HEADINGS[block_id]
            role = inferred["role"]
            confidence = inferred["confidence"]
            reason = inferred["reason"]

        # Handle split heading continuation.
        continuation = HEADING_CONTINUATIONS.get(block_id)

        if continuation:
            role = "heading_continuation"
            confidence = 0.95
            reason = continuation["reason"]

        # Unresolved candidates are not structural headings: they must
        # not open or close any hierarchy level. They stay in the review.
        proposed_unresolved_role = None
        if role and (role.endswith("_candidate")
                     or role == "ambiguous_heading"):
            proposed_unresolved_role = role
            role = None

        # Reset hierarchy when a new form begins.
        if role == "form_heading":
            current_form = block_id
            current_topic = None
            current_subtopic = None
            current_section = None

        parent_block_id = None

        # Any heading at section level or above closes the open subsection.
        if role in {"form_heading", "topic", "subtopic", "section",
                    "revision_section", "practical_section",
                    "marking_scheme"}:
            current_subsection = None

        if role == "topic":
            parent_block_id = current_form
            current_topic = block_id
            current_subtopic = None
            current_section = None

        elif role == "subtopic":
            parent_block_id = current_topic or current_form
            current_subtopic = block_id
            current_section = None

        elif role == "section":
            parent_block_id = (
                current_subtopic
                or current_topic
                or current_form
            )
            current_section = block_id

        elif role == "subsection":
            parent_block_id = (
                current_section
                or current_subtopic
                or current_topic
                or current_form
            )
            current_subsection = block_id

        elif role == "revision_section":
            parent_block_id = current_topic or current_form
            current_subtopic = None
            current_section = block_id

        elif role in {"practical_section", "marking_scheme"}:
            parent_block_id = current_form
            current_topic = None
            current_subtopic = None
            current_section = block_id

        elif role == "heading_continuation":
            parent_block_id = continuation["continues_block_id"]

        # Determine the current topic context for every record.
        if role == "topic":
            topic_id = block_id
            subtopic_id = None
            section_id = None

        elif role == "subtopic":
            topic_id = current_topic
            subtopic_id = block_id
            section_id = None

        elif role == "section":
            topic_id = current_topic
            subtopic_id = current_subtopic
            section_id = block_id

        elif role == "subsection":
            topic_id = current_topic
            subtopic_id = current_subtopic
            section_id = current_section

        elif role in {"revision_section", "practical_section",
                      "marking_scheme"}:
            topic_id = current_topic
            subtopic_id = None
            section_id = block_id

        elif role == "heading_continuation":
            topic_id = current_topic
            subtopic_id = current_subtopic
            section_id = current_section

        else:
            topic_id = current_topic
            subtopic_id = current_subtopic
            section_id = current_section
            # Ordinary content (no structural role) hangs off the
            # innermost open heading. Form headings keep parent None.
            if role is None:
                parent_block_id = (
                    current_subsection
                    or current_section
                    or current_subtopic
                    or current_topic
                    or current_form
                )

        # Structural headings above subsection level reset it above, so
        # this is the heading itself, the open subsection, or None.
        subsection_id = current_subsection

        # Add hierarchy metadata without deleting original fields.
        record["hierarchy_role"] = role or "content"
        record["unresolved_heading_role"] = proposed_unresolved_role
        record["parent_block_id"] = parent_block_id
        record["topic_block_id"] = topic_id
        record["subtopic_block_id"] = subtopic_id
        record["section_block_id"] = section_id
        record["subsection_block_id"] = subsection_id
        record["hierarchy_confidence"] = confidence
        record["hierarchy_reason"] = reason

        if role in {"topic", "subtopic", "section", "subsection",
                    "form_heading", "revision_section",
                    "practical_section", "marking_scheme"}:
            record["logical_heading_id"] = f"heading_{block_id}"

        elif continuation:
            record["logical_heading_id"] = continuation[
                "logical_heading_id"
            ]

        else:
            record["logical_heading_id"] = None

        # Flag uncertain candidate headings for manual review.
        if (
            proposed_role == "ambiguous_heading"
            or (
                proposed_role
                and proposed_role.endswith("_candidate")
                and block_id not in ROLE_OVERRIDES
            )
        ):
            review_items.append({
                "block_id": block_id,
                "form_level": form_level,
                "text": record.get("text", ""),
                "proposed_role": proposed_role,
                "assigned_role": role,
                "confidence": confidence,
                "reason": reason,
            })

        counts[record["hierarchy_role"]] += 1
        output_records.append(record)

    # Write the hierarchy-enriched JSONL.
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for record in output_records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    # Write a review report.
    with REVIEW_FILE.open("w", encoding="utf-8") as f:
        f.write("CHEMISTRY HIERARCHY REVIEW\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Candidates requiring review: {len(review_items)}\n\n")

        for item in review_items:
            f.write(
                f"{item['block_id']} | Form {item['form_level']} | "
                f"{item['proposed_role']} -> {item['assigned_role']}\n"
            )
            f.write(f"Text: {item['text']}\n")
            f.write(f"Confidence: {item['confidence']}\n")
            f.write(f"Reason: {item['reason']}\n")
            f.write("-" * 70 + "\n")

    print("\nHIERARCHY BUILD COMPLETE")
    print("=" * 40)
    print(f"Source blocks: {len(blocks)}")
    print(f"Output blocks: {len(output_records)}")
    print(f"Review items: {len(review_items)}")

    print("\nHierarchy role counts:")
    for role, count in sorted(counts.items()):
        print(f"{role}: {count}")

    print(f"\nOutput: {OUTPUT_FILE}")
    print(f"Review: {REVIEW_FILE}")


if __name__ == "__main__":
    main()
