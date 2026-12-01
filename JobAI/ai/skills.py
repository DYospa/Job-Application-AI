"""Skill vocabulary and extractor, shared by resumes and job postings.

Using one vocabulary on both sides means "Python 3", "python" and "Py" in a
resume all line up with "Python" in a posting.

The built-in vocabulary is grouped like O*NET's categories (technology skills,
data/analytics, business, healthcare, trades, soft skills). If the O*NET
"Technology Skills.txt" file is in ``data/raw/onet/`` (or the path in the
``ONET_TECH_SKILLS`` env var), its hot technologies are added on load.
"""

import os
import re
from functools import lru_cache
from pathlib import Path

# canonical name -> (category, aliases). Aliases are matched case-insensitively
# on word boundaries; the canonical name itself is always an alias.
SKILLS = {
    # programming languages
    "Python": ("programming", ["python3", "python 3"]),
    "R": ("programming", ["r programming", "rstudio", "r studio", "tidyverse"]),
    "SQL": ("programming", ["structured query language", "t-sql", "tsql", "pl/sql", "plsql"]),
    "Java": ("programming", []),
    "JavaScript": ("programming", ["js", "ecmascript", "es6"]),
    "TypeScript": ("programming", []),
    "C": ("programming", ["c language", "ansi c"]),
    "C++": ("programming", ["cpp"]),
    "C#": ("programming", ["c sharp", "csharp"]),
    "Go": ("programming", ["golang"]),
    "Rust": ("programming", []),
    "Scala": ("programming", []),
    "Kotlin": ("programming", []),
    "Swift": ("programming", []),
    "PHP": ("programming", []),
    "Ruby": ("programming", ["ruby on rails", "rails"]),
    "MATLAB": ("programming", []),
    "SAS": ("programming", ["sas enterprise"]),
    "Bash": ("programming", ["shell scripting", "shell script", "unix shell"]),
    "PowerShell": ("programming", []),
    "VBA": ("programming", ["visual basic"]),
    "HTML": ("web", ["html5"]),
    "CSS": ("web", ["css3", "sass", "scss"]),
    # web / app frameworks
    "React": ("web", ["react.js", "reactjs"]),
    "Angular": ("web", ["angularjs", "angular.js"]),
    "Vue": ("web", ["vue.js", "vuejs"]),
    "Node.js": ("web", ["nodejs", "node js", "express.js", "expressjs"]),
    "Django": ("web", []),
    "Flask": ("web", []),
    "FastAPI": ("web", []),
    "Spring": ("web", ["spring boot", "springboot"]),
    ".NET": ("web", ["dotnet", "asp.net", ".net core"]),
    "REST APIs": ("web", ["rest api", "restful", "rest apis", "restful apis", "api development"]),
    "GraphQL": ("web", []),
    # data / ML
    "Machine Learning": ("data_science", ["ml", "machine-learning"]),
    "Deep Learning": ("data_science", ["neural networks", "neural network"]),
    "Natural Language Processing": ("data_science", ["nlp", "text mining"]),
    "Computer Vision": ("data_science", ["image processing", "opencv"]),
    "Statistics": ("data_science", ["statistical analysis", "statistical modeling",
                                    "statistical methods", "hypothesis testing"]),
    "A/B Testing": ("data_science", ["ab testing", "a/b tests", "experimentation"]),
    "Regression": ("data_science", ["linear regression", "logistic regression"]),
    "Classification": ("data_science", []),
    "Clustering": ("data_science", ["k-means", "kmeans"]),
    "Time Series": ("data_science", ["forecasting", "time-series"]),
    "Data Analysis": ("data_science", ["data analytics", "analyzing data", "analyze data",
                                       "data analyst", "analyzed data"]),
    "Data Visualization": ("data_science", ["data viz", "dashboards", "dashboarding"]),
    "Data Mining": ("data_science", []),
    "Data Cleaning": ("data_science", ["data wrangling", "data preparation", "data cleansing"]),
    "Feature Engineering": ("data_science", []),
    "pandas": ("data_science", []),
    "NumPy": ("data_science", ["numpy"]),
    "scikit-learn": ("data_science", ["sklearn", "scikit learn"]),
    "TensorFlow": ("data_science", ["tensorflow", "keras"]),
    "PyTorch": ("data_science", ["torch"]),
    "XGBoost": ("data_science", ["lightgbm", "gradient boosting"]),
    "Matplotlib": ("data_science", ["seaborn", "plotly"]),
    "Jupyter": ("data_science", ["jupyter notebook", "jupyter notebooks", "colab"]),
    "LLMs": ("data_science", ["large language models", "large language model", "generative ai",
                              "genai", "gpt", "prompt engineering"]),
    "MLOps": ("data_science", ["mlflow", "model deployment", "weights & biases", "wandb"]),
    # data engineering / databases
    "Spark": ("data_engineering", ["apache spark", "pyspark", "spark sql"]),
    "Hadoop": ("data_engineering", ["hdfs", "mapreduce", "hive"]),
    "Kafka": ("data_engineering", ["apache kafka"]),
    "Airflow": ("data_engineering", ["apache airflow"]),
    "ETL": ("data_engineering", ["elt", "data pipelines", "data pipeline", "etl pipelines"]),
    "Data Warehousing": ("data_engineering", ["data warehouse", "data warehouses"]),
    "Snowflake": ("data_engineering", []),
    "Databricks": ("data_engineering", []),
    "dbt": ("data_engineering", []),
    "BigQuery": ("data_engineering", ["google bigquery"]),
    "Redshift": ("data_engineering", ["amazon redshift"]),
    "PostgreSQL": ("database", ["postgres", "postgresql"]),
    "MySQL": ("database", []),
    "SQL Server": ("database", ["microsoft sql server", "mssql", "ssis", "ssrs"]),
    "Oracle": ("database", ["oracle database", "oracle db"]),
    "MongoDB": ("database", ["mongo"]),
    "NoSQL": ("database", ["cassandra", "dynamodb"]),
    "SQLite": ("database", []),
    "Database Design": ("database", ["data modeling", "data modelling", "er diagrams",
                                     "normalization", "relational databases"]),
    # cloud / devops
    "AWS": ("cloud", ["amazon web services", "ec2", "s3", "lambda", "sagemaker"]),
    "Azure": ("cloud", ["microsoft azure"]),
    "Google Cloud": ("cloud", ["gcp", "google cloud platform"]),
    "Docker": ("devops", ["containers", "containerization"]),
    "Kubernetes": ("devops", ["k8s"]),
    "Terraform": ("devops", ["infrastructure as code"]),
    "CI/CD": ("devops", ["continuous integration", "continuous delivery", "jenkins",
                         "github actions", "gitlab ci"]),
    "Git": ("devops", ["github", "gitlab", "bitbucket", "version control"]),
    "Linux": ("devops", ["unix", "ubuntu", "red hat"]),
    "Cybersecurity": ("security", ["information security", "network security", "infosec",
                                   "siem", "penetration testing"]),
    "Networking": ("it", ["tcp/ip", "dns", "lan/wan", "cisco", "routing and switching"]),
    "Technical Support": ("it", ["help desk", "helpdesk", "desktop support", "troubleshooting"]),
    "Agile": ("project_management", ["scrum", "kanban", "sprint planning"]),
    "Jira": ("project_management", ["confluence"]),
    "Software Testing": ("devops", ["unit testing", "qa testing", "test automation", "selenium",
                                    "pytest", "junit"]),
    # BI / office
    "Tableau": ("bi", []),
    "Power BI": ("bi", ["powerbi", "power-bi"]),
    "Looker": ("bi", []),
    "Excel": ("office", ["microsoft excel", "ms excel", "spreadsheets", "pivot tables",
                         "vlookup"]),
    "Microsoft Office": ("office", ["ms office", "microsoft office suite", "microsoft 365",
                                    "office 365", "word", "powerpoint", "outlook"]),
    "Google Workspace": ("office", ["google sheets", "google docs", "g suite"]),
    "SAP": ("business_software", ["sap erp", "sap hana"]),
    "Salesforce": ("business_software", ["sfdc"]),
    "CRM": ("business_software", ["hubspot", "customer relationship management"]),
    "ERP": ("business_software", ["oracle erp", "netsuite", "enterprise resource planning"]),
    "QuickBooks": ("business_software", []),
    "Adobe Creative Suite": ("design", ["photoshop", "illustrator", "indesign",
                                        "adobe creative cloud", "premiere pro"]),
    "Figma": ("design", ["sketch", "adobe xd"]),
    "UX Design": ("design", ["user experience", "ui/ux", "ux/ui", "wireframing",
                             "user research"]),
    "AutoCAD": ("engineering", ["cad", "solidworks", "revit"]),
    # business
    "Project Management": ("project_management", ["pmp", "project planning",
                                                  "program management"]),
    "Product Management": ("business", ["product roadmap", "product strategy"]),
    "Business Analysis": ("business", ["requirements gathering", "business requirements",
                                       "process improvement"]),
    "Financial Analysis": ("finance", ["financial modeling", "financial modelling",
                                       "valuation", "fp&a"]),
    "Accounting": ("finance", ["gaap", "accounts payable", "accounts receivable",
                               "general ledger", "reconciliation", "reconciliations",
                               "bookkeeping"]),
    "Budgeting": ("finance", ["forecasting budgets", "budget management"]),
    "Auditing": ("finance", ["audit", "internal audit", "sox"]),
    "Tax": ("finance", ["tax preparation", "taxation"]),
    "Risk Management": ("finance", ["risk assessment", "risk analysis"]),
    "Insurance": ("finance", ["underwriting", "claims processing", "claims handling"]),
    "Sales": ("sales", ["business development", "lead generation", "account management",
                        "cold calling", "b2b sales", "closing deals"]),
    "Marketing": ("marketing", ["digital marketing", "marketing campaigns",
                                "brand management"]),
    "SEO": ("marketing", ["search engine optimization", "sem", "google ads"]),
    "Social Media": ("marketing", ["social media marketing", "content creation"]),
    "Customer Service": ("service", ["customer support", "client service", "customer care",
                                     "customer experience"]),
    "Supply Chain": ("operations", ["logistics", "procurement", "inventory management",
                                    "purchasing", "sourcing"]),
    "Operations Management": ("operations", ["operations", "process optimization",
                                             "lean", "six sigma"]),
    "Human Resources": ("hr", ["recruiting", "talent acquisition", "onboarding", "hris",
                               "payroll", "employee relations"]),
    "Legal": ("legal", ["contract review", "compliance", "regulatory compliance", "paralegal"]),
    # healthcare
    "Patient Care": ("healthcare", ["patient-care", "bedside care"]),
    "Nursing": ("healthcare", ["registered nurse", "rn", "lpn", "bsn"]),
    "EHR": ("healthcare", ["electronic health records", "emr", "epic", "cerner"]),
    "Medical Terminology": ("healthcare", []),
    "Phlebotomy": ("healthcare", []),
    "CPR": ("healthcare", ["bls", "acls", "first aid"]),
    "HIPAA": ("healthcare", []),
    "Medical Coding": ("healthcare", ["icd-10", "cpt coding", "medical billing"]),
    "Pharmacy": ("healthcare", ["pharmacist", "pharmacy technician"]),
    # trades / field
    "CDL": ("trades", ["commercial driver's license", "cdl-a", "cdl a", "class a cdl"]),
    "Forklift": ("trades", ["forklift certified", "pallet jack"]),
    "Maintenance": ("trades", ["preventive maintenance", "equipment maintenance"]),
    "Electrical": ("trades", ["electrician", "electrical systems", "wiring"]),
    "HVAC": ("trades", []),
    "Welding": ("trades", []),
    "CNC": ("trades", ["cnc machining", "machining"]),
    "OSHA": ("trades", ["osha 10", "osha 30", "workplace safety"]),
    "Quality Control": ("operations", ["quality assurance", "inspection", "iso 9001"]),
    "Food Safety": ("service", ["servsafe", "food handling", "food handler"]),
    "Teaching": ("education", ["lesson planning", "curriculum development", "classroom management",
                               "tutoring"]),
    # soft skills
    "Communication": ("soft", ["communication skills", "written communication",
                               "verbal communication", "presentation skills", "public speaking"]),
    "Leadership": ("soft", ["team leadership", "people management", "mentoring", "coaching",
                            "supervisory"]),
    "Teamwork": ("soft", ["collaboration", "team player", "cross-functional"]),
    "Problem Solving": ("soft", ["problem-solving", "critical thinking", "analytical skills"]),
    "Time Management": ("soft", ["organizational skills", "prioritization", "multitasking"]),
    "Attention to Detail": ("soft", ["detail-oriented", "detail oriented"]),
    "Bilingual": ("soft", ["spanish", "bilingual spanish", "fluent in spanish", "french",
                           "mandarin"]),
}

SOFT = {name for name, (cat, _) in SKILLS.items() if cat == "soft"}
# aliases that are also everyday words: only count them written exactly like this
# (e.g. "Word" the program, not "word"; "Epic" the EHR, not "epic")
EXACT_CASE = {"word": "Word", "outlook": "Outlook", "epic": "Epic", "sketch": "Sketch",
              "lambda": "Lambda", "hive": "Hive", "lean": "Lean", "torch": "Torch",
              "spring": "Spring", "swift": "Swift", "rust": "Rust", "rn": "RN", "sem": "SEM",
              "ml": "ML", "rails": "Rails", "audit": "Audit", "sales": "Sales",
              "operations": "Operations", "unix": "Unix", "french": "French",
              "spanish": "Spanish", "mandarin": "Mandarin", "s3": "S3", "cad": "CAD",
              "dns": "DNS", "lpn": "LPN", "bsn": "BSN", "bls": "BLS", "elt": "ELT",
              "js": "JS", "gpt": "GPT", "containers": "Containers", "inspection": "Inspection",
              "emr": "EMR", "tax": "Tax", "legal": "Legal", "wiring": "Wiring"}
# aliases that need surrounding context to count (e.g. "R" alone is risky)
# one/two-letter languages only count when they sit next to a list separator
# ("Python, R, SQL", "C/C++", "Languages: Go"), not in "R&D" or "plan C"
_SEP_BEFORE = r"(?:(?<=[,/:;(|])|(?<=[,/:;(|] ))"
_SEP_AFTER = r"(?=\s*[,/;)|]|\s*$)"
STRICT_ALIASES = {
    "r": _SEP_BEFORE + r"R(?![\w&])|(?<![\w&])R" + _SEP_AFTER + r"(?<=[,/:;(|] R)|"
         r"\bR (?:programming|studio)\b",
    "c": _SEP_BEFORE + r"C(?![\w+#&])|(?:^|(?<=\s))C(?=\s*[,/]\s*(?:C\+\+|C#|Java|Python))",
    "go": _SEP_BEFORE + r"Go(?!\w)|\bGolang\b",
}


def _onet_path():
    env = os.environ.get("ONET_TECH_SKILLS")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data" / "raw" / "onet" / "Technology Skills.txt"


def _load_onet_hot(path):
    """Read O*NET Technology Skills.txt and return hot technology names."""
    try:
        import pandas as pd
        d = pd.read_csv(path, sep="\t")
    except Exception:
        return []
    hot = d[d.get("Hot Technology", "N") == "Y"]["Example"].dropna().unique()
    return [h for h in hot if 2 < len(h) < 40]


@lru_cache(maxsize=1)
def vocabulary():
    """Return [(canonical, category, compiled regex)], longest aliases first."""
    entries = []
    extra = {}
    path = _onet_path()
    if path.exists():
        for name in _load_onet_hot(path):
            if not any(name.lower() == k.lower() for k in SKILLS):
                extra[name] = ("onet_technology", [])
    for canonical, (category, aliases) in {**SKILLS, **extra}.items():
        for alias in [canonical] + aliases:
            key = alias.lower()
            if key in STRICT_ALIASES:
                pattern = re.compile(STRICT_ALIASES[key], re.M)
            elif key in EXACT_CASE:
                exact = EXACT_CASE[key]
                pattern = re.compile(r"(?<![\w+#.])(?:" + re.escape(exact) + "|"
                                     + re.escape(exact.upper()) + r")(?![\w+#])")
            else:
                pattern = re.compile(r"(?<![\w+#.])" + re.escape(alias) + r"(?![\w+#])", re.I)
            entries.append((canonical, category, alias, pattern))
    entries.sort(key=lambda e: -len(e[2]))
    return entries


def extract_skills(text, include_soft=True):
    """Find skills in free text.

    Args:
        text: Resume or posting text.
        include_soft: Keep soft skills (communication, leadership, ...).

    Returns:
        Sorted list of canonical skill names found.
    """
    if not text:
        return []
    found = set()
    for canonical, _cat, _alias, pattern in vocabulary():
        if canonical in found:
            continue
        if pattern.search(text):
            found.add(canonical)
    if not include_soft:
        found -= SOFT
    return sorted(found)


def category_of(skill):
    """Category for a canonical skill name ('other' if unknown)."""
    return SKILLS.get(skill, ("other", []))[0]


def normalize_skill_list(items):
    """Map a list of free-form skill strings (e.g. a resume Skills section) to canonical names.

    Unknown items are kept as-is (title-cased) so nothing the user wrote is lost.
    """
    out = []
    for item in items or []:
        hits = extract_skills(item)
        if hits:
            out.extend(hits)
        elif isinstance(item, str) and 1 < len(item.strip()) <= 40:
            out.append(item.strip())
    seen, result = set(), []
    for s in out:
        if s.lower() not in seen:
            seen.add(s.lower())
            result.append(s)
    return result
