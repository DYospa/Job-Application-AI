"""Conservative, exact alias normalization for candidate and job skills."""
import re
import unicodedata

ALIASES = {
    'Machine Learning': ('ML',), 'Natural Language Processing': ('NLP',),
    'Artificial Intelligence': ('AI',), 'Deep Learning': (),
    'JavaScript': ('JS', 'Java Script'), 'TypeScript': ('TS',),
    'Microsoft Excel': ('Excel', 'MS Excel'),
    'Microsoft Word': ('MS Word',), 'Microsoft PowerPoint': ('MS PowerPoint', 'PowerPoint'),
    'Microsoft Office': ('MS Office', 'Microsoft Office Suite'),
    'PostgreSQL': ('Postgres',), 'scikit-learn': ('sklearn', 'scikit learn'),
    'PyTorch': (), 'TensorFlow': (), 'Python': (), 'SQL': (), 'MySQL': (),
    'Java': (), 'C': (), 'C++': (), 'C#': (), 'R': (), 'Bash': (),
    'Amazon Web Services': ('AWS',), 'Google Cloud Platform': ('GCP',),
    'Microsoft Azure': ('Azure',), 'GitHub': (), 'Git': (), 'Tableau': (),
    'Power BI': ('PowerBI',), 'NumPy': (), 'pandas': (), 'Docker': (),
    'Kubernetes': ('K8s',), 'React': ('React.js', 'ReactJS'),
    'Node.js': ('NodeJS', 'Node JS'), 'HTML': (), 'CSS': (),
    'Data Visualization': (), 'Data Science': (), 'Database Management': (),
    'Data Analysis': (), 'Customer Service': (), 'Teamwork': (), 'Leadership': (),
    'Project Management': (), 'Quality Assurance': ('QA',),
    'Structured Query Language': (),
}
# SQL is an exact synonym, not a synonym for a specific database product.
ALIASES['SQL'] = ('Structured Query Language',)
del ALIASES['Structured Query Language']

def _clean(value):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', value)).strip()

_LOOKUP = {}
for canonical, aliases in ALIASES.items():
    for alias in (canonical, *aliases):
        key = _clean(alias).casefold()
        if key in _LOOKUP and _LOOKUP[key] != canonical:
            raise ValueError(f'Conflicting skill alias: {alias}')
        _LOOKUP[key] = canonical


def normalize_skill(value):
    """Return a canonical skill or preserve unknown text; never infer skills."""
    if not isinstance(value, str):
        return ''
    cleaned = _clean(value)
    return _LOOKUP.get(cleaned.casefold(), cleaned)


def normalize_skills(values):
    """Normalize and deduplicate in input order; tolerate missing values."""
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple)):
        return []
    result, seen = [], set()
    for value in values:
        skill = normalize_skill(value)
        key = skill.casefold()
        if skill and key not in seen:
            seen.add(key)
            result.append(skill)
    return result
