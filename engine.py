import re
import io
import pdfplumber
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FEATURES = ['tfidf','semantic','skill','experience','education']
WEIGHTS = {'Entry-level':[.20,.25,.35,.05,.15], 'Technical':[.20,.20,.40,.15,.05], 'Senior':[.10,.20,.25,.35,.10]}
SKILLS = ['Python','SQL','Java','C++','JavaScript','HTML','CSS','Machine Learning','Deep Learning','NLP','spaCy','scikit-learn','Streamlit','Pandas','NumPy','TensorFlow','PyTorch','Power BI','Excel','Git','Docker','AWS','Azure','Flask','React','Statistics','Data Analysis','Predictive Modelling','RAG','LLM','Linux','Tableau']

def extract(data, name):
    if name.lower().endswith('.pdf'):
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            return '\n'.join(p.extract_text() or '' for p in pdf.pages)
    if name.lower().endswith('.docx'):
        doc=Document(io.BytesIO(data))
        return '\n'.join([p.text for p in doc.paragraphs]+[c.text for t in doc.tables for r in t.rows for c in r.cells])
    raise ValueError('Unsupported format')

def clean(text):
    return ' '.join(text.lower().split())

def contains(text, term):
    return bool(re.search(r'(?<!\w)'+re.escape(clean(term))+r'(?!\w)',clean(text)))

def lexical(a,b):
    try:
        m=TfidfVectorizer(stop_words='english',ngram_range=(1,2)).fit_transform([a,b])
        return float(cosine_similarity(m[0:1],m[1:2])[0,0])
    except ValueError: return 0.0

def years(text):
    return max([float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b',text.lower())],default=0)

def education(text):
    for level, pattern in [(4,r'\b(ph\.?d|doctorate)\b'),(3,r'\b(m\.?tech|m\.?sc|mba|master(?:s|\'s)?)\b'),(2,r'\b(b\.?tech|b\.?e\b|b\.?sc|bachelor(?:s|\'s)?)\b'),(1,r'\bdiploma\b')]:
        if re.search(pattern,text.lower()): return level
    return 0

def score(jd,resume,nlp,role,required,minimum_years,minimum_education):
    a,b=clean(jd),clean(resume)
    da,db=nlp(a),nlp(b)
    semantic=max(0,min(1,float(da.similarity(db)))) if da.vector_norm and db.vector_norm else 0.0
    found=[s for s in required if contains(b,s)]
    missing=[s for s in required if s not in found]
    parts=[lexical(a,b),semantic,len(found)/len(required) if required else 1.0,min(1,years(b)/minimum_years) if minimum_years else 1.0,min(1,education(b)/minimum_education) if minimum_education else 1.0]
    weights=WEIGHTS[role]
    return {'parts':dict(zip(FEATURES,parts)), 'contributions':dict(zip(FEATURES,[100*p*w for p,w in zip(parts,weights)])), 'score':round(100*sum(p*w for p,w in zip(parts,weights)),2),'found':found,'missing':missing}

def counterfactual(text,old,new):
    if not old.strip(): raise ValueError('Enter an original term')
    return re.sub(r'(?<!\w)'+re.escape(old)+r'(?!\w)',lambda _:new,text,flags=re.I)
