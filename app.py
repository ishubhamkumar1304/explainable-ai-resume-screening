import hashlib
import pandas as pd
import streamlit as st
import spacy
from sklearn.linear_model import LogisticRegression
from engine import *

st.set_page_config(page_title='Explainable Resume Screening',page_icon='📄',layout='wide')
@st.cache_resource
def load_model(): return spacy.load('en_core_web_md')
st.title('Explainable AI Resume Screening')
st.caption('CSE435 | Decision support prototype • Human review required')
try: nlp=load_model()
except OSError:
    st.error('Install the spaCy model: python -m spacy download en_core_web_md'); st.stop()
role=st.sidebar.selectbox('Role profile',list(WEIGHTS),index=1)
st.sidebar.dataframe(pd.DataFrame({'Factor':FEATURES,'Weight (%)':[round(w*100) for w in WEIGHTS[role]]}),hide_index=True)
jd=st.text_area('Job description',height=180)
custom=st.text_input('Additional required skills (comma separated)')
required=list(dict.fromkeys([s for s in SKILLS if contains(jd,s)]+[s.strip() for s in custom.split(',') if s.strip()]))
st.write('Required skills:', ', '.join(required) or 'None detected; enter skills manually.')
minimum_years=st.number_input('Minimum years of experience',0.0,40.0,0.0,.5)
edu=st.selectbox('Minimum education',['Not specified','Diploma','Bachelor','Master','Doctorate'])
minimum_education=['Not specified','Diploma','Bachelor','Master','Doctorate'].index(edu)
files=st.file_uploader('Upload resumes',type=['pdf','docx'],accept_multiple_files=True)
if 'feedback' not in st.session_state: st.session_state.feedback={}
if not jd.strip() or not files: st.info('Enter a job description and upload resumes to begin.'); st.stop()
records=[]
for f in files:
    try:
        data=f.getvalue(); text=extract(data,f.name)
        if not text.strip(): st.warning(f'{f.name}: no extractable text; scanned PDFs need OCR.'); continue
        result=score(jd,text,nlp,role,required,minimum_years,minimum_education)
        key=hashlib.sha256(data+repr((jd,role,required,minimum_years,minimum_education)).encode()).hexdigest()
        records.append(dict(result,name=f.name,text=text,key=key))
    except Exception as e: st.warning(f'{f.name}: {e}')
if not records: st.stop()
records.sort(key=lambda r:(-r['score'],r['name']))
ranking,explain,gaps,feedback,audit=st.tabs(['Ranked results','Score explanation','Skill gaps','Recruiter feedback','Fairness audit'])
with ranking:
    st.success(f'Text extracted from {len(records)} of {len(files)} files')
    df=pd.DataFrame([{'Rank':i+1,'Candidate':r['name'],'Score':r['score'],**{k:round(v*100,2) for k,v in r['parts'].items()}} for i,r in enumerate(records)])
    st.dataframe(df,hide_index=True); st.bar_chart(df.set_index('Candidate')['Score']); st.download_button('Download ranking CSV',df.to_csv(index=False),'ranking.csv','text/csv')
with explain:
    r=records[st.selectbox('Candidate',range(len(records)),format_func=lambda i:records[i]['name'],key='explain')]
    st.metric('Final score / 100',r['score']); st.dataframe(pd.DataFrame({'Factor':FEATURES,'Raw score (%)':[round(r['parts'][k]*100,2) for k in FEATURES],'Weight (%)':[w*100 for w in WEIGHTS[role]],'Contribution':[round(r['contributions'][k],2) for k in FEATURES]}),hide_index=True)
    st.bar_chart(pd.Series(r['contributions']))
with gaps:
    r=records[st.selectbox('Candidate',range(len(records)),format_func=lambda i:records[i]['name'],key='gaps')]
    st.write(f"{len(r['found'])} of {len(required)} required skills found")
    st.write('Found:',', '.join(r['found']) or 'None')
    for s in r['missing']: st.write(f'**{s}** — Verify experience with this skill; if needed, practice it through a relevant project.')
    st.caption('Missing text evidence does not establish missing ability.')
with feedback:
    r=records[st.selectbox('Candidate',range(len(records)),format_func=lambda i:records[i]['name'],key='feedback_candidate')]
    verdict=st.radio('Verdict',['Shortlist','Hold','Reject'],horizontal=True)
    if st.button('Save feedback'):
        st.session_state.feedback[r['key']]={'name':r['name'],'verdict':verdict,'features':list(r['parts'].values())}; st.success('Feedback saved for this session.')
    rows=list(st.session_state.feedback.values()); st.write(f'{len(rows)} labelled records')
    if rows: st.dataframe(pd.DataFrame(rows)[['name','verdict']],hide_index=True)
    train=[x for x in rows if x['verdict']!='Hold']; labels=[int(x['verdict']=='Shortlist') for x in train]
    if len(train)>=20 and min(labels.count(0),labels.count(1))>=5:
        model=LogisticRegression().fit([x['features'] for x in train],labels)
        st.write('Exploratory coefficients (review only):',dict(zip(FEATURES,model.coef_[0].round(3))))
    else: st.warning('More labelled examples are needed (at least 20 non-hold records, 5 per class).')
    st.caption('Feedback never automatically changes ranking. Session data is not permanent.')
with audit:
    r=records[st.selectbox('Candidate',range(len(records)),format_func=lambda i:records[i]['name'],key='audit_candidate')]
    old=st.text_input('Original name or pronoun'); new=st.text_input('Replacement name or pronoun')
    if st.button('Run counterfactual audit'):
        if not old.strip() or not new.strip() or not contains(r['text'],old): st.error('Enter a term present in the resume and a replacement.')
        else:
            changed=counterfactual(r['text'],old,new); after=score(jd,changed,nlp,role,required,minimum_years,minimum_education)['score']; st.write({'Original':r['score'],'Modified':after,'Difference':round(after-r['score'],2)})
    st.caption('A narrow sensitivity diagnostic, not proof of fairness or legal compliance.')
