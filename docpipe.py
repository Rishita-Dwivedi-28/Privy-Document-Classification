"""
docpipe.py - cost-aware cascade for classifying a 5M-object bucket into 15 classes under Rs 1,00,000.

Every stage's cost is MEASURED (wall-clock seconds on this machine) and converted to rupees with the
assignment's rate card:  CPU box Rs32/hr for 8 vCPU = Rs4 per vCPU-hour; x SAFETY for orchestration/S3 latency.
Default: no LLM API is called. Unresolved documents are sent to review.
Optional LLM callbacks receive text only; API cost estimates are not measured usage.

Stages:  S0 manifest dedupe -> S1 route/extract (digital) | thumbnail (scan) -> S2 OCR top of page 1
         -> S3 validated rules -> S4 char n-gram TF-IDF+LR (per-class calibrated thresholds)
         -> S5 LLM on page-1 text -> S6 human review.  Budget controller adjusts S4 thresholds in-flight.
"""
import os, sys, json, time, pickle, re, random
import numpy as np
from PIL import Image
import gen_data as G
from gen_data import CLASSES, CRITICAL, C, PRIOR

BASE = os.path.dirname(os.path.abspath(__file__))
BUCKET = os.environ.get("DOCPIPE_BUCKET", os.path.join(BASE, "bucket"))
ART = os.environ.get("DOCPIPE_ARTIFACTS", os.path.join(BASE, "artifacts")); os.makedirs(ART, exist_ok=True)
RS_PER_CPU_SEC = 32.0/8/3600          # Rs per vCPU-second (8 vCPU box @ Rs32/hr)
SAFETY = 2.0                          # x2 for I/O wait, orchestration, idle capacity (conservative)
STORAGE_RS = 0.033/1000               # per object read
LLM_IN, LLM_OUT = 22/1e6, 88/1e6      # Rs per token
PROMPT_OVERHEAD_TOK = 220             # class list + instructions
N_TOTAL, CAP = 5_000_000, 100_000
def rs(sec): return sec*RS_PER_CPU_SEC*SAFETY

# ------------------------------------------------------------------ per-file stage executors (measured)
def thumb_feat(img):
    return np.asarray(img.convert("L").resize((40,56),Image.BILINEAR),dtype=np.float32).ravel()/255.0

def run_digital(path, fmt):
    """returns text, seconds. For PDF returns text='' when no text layer (=> scan path)."""
    t0=time.perf_counter(); tx=""
    try:
        if fmt in ("pdf_text","pdf_scan"):
            import pypdf; rd=pypdf.PdfReader(path); tx=(rd.pages[0].extract_text() or "")
        elif fmt=="docx":
            import docx; d=docx.Document(path); tx="\n".join(p.text for p in d.paragraphs[:60])
            for tb in d.tables[:2]:
                for row in tb.rows[:12]: tx+="\n"+" | ".join(c.text for c in row.cells)
        elif fmt=="xlsx":
            import openpyxl; wb=openpyxl.load_workbook(path,read_only=True); ws=wb.active
            tx="\n".join(" | ".join("" if c is None else str(c) for c in row) for row in ws.iter_rows(min_row=1,max_row=40,values_only=True))
        elif fmt=="eml":
            import email; from email import policy
            m=email.message_from_binary_file(open(path,"rb"),policy=policy.default); b=m.get_body(preferencelist=("plain",))
            tx=(m["Subject"] or "")+"\n"+(b.get_content() if b else "")
        elif fmt=="pptx":
            from pptx import Presentation; prs=Presentation(path); parts=[]
            for sl in list(prs.slides)[:2]:
                for sh in sl.shapes:
                    if sh.has_text_frame: parts.append(sh.text_frame.text)
            tx="\n".join(parts)
        elif fmt=="msg":
            import olefile; ole=olefile.OleFileIO(path)
            sj=ole.openstream("__substg1.0_0037001F").read().decode("utf-16le").strip(); bd=ole.openstream("__substg1.0_1000001F").read().decode("utf-16le").strip(); tx=sj+"\n"+bd
        elif fmt=="rtf":
            raw=open(path,errors="ignore").read(20000); raw=re.sub(r"\\par[d]?\s?","\n",raw); raw=re.sub(r"\{\\\*[^}]*\}|\{\\fonttbl.*?\}\}","",raw,flags=re.S)
            raw=re.sub(r"\\'[0-9a-fA-F]{2}","",raw); raw=re.sub(r"\\[a-zA-Z]+-?\d*\s?","",raw); tx=raw.replace("{","").replace("}","").replace("\\\\","\\")
        elif fmt=="csv": tx=open(path,errors="ignore").read(4000).replace(","," | ")
        else: tx=open(path,errors="ignore").read(4000)
    except Exception as e: tx=""
    return tx[:6000], time.perf_counter()-t0

def load_scan_image(path, fmt):
    t0=time.perf_counter()
    if fmt=="pdf_scan":
        import pypdfium2 as pdfium; pdf=pdfium.PdfDocument(path); img=pdf[0].render(scale=1.5).to_pil().convert("L")
    else: img=Image.open(path).convert("L")
    return img, time.perf_counter()-t0

def run_ocr(img, frac=0.55):
    import pytesseract
    t0=time.perf_counter(); w,h=img.size
    tx=pytesseract.image_to_string(img.crop((0,0,w,int(h*frac))),config="--psm 6")   # top part of page 1 only
    return tx, time.perf_counter()-t0

# ------------------------------------------------------------------ training (counted as fixed cost)
def train_models(deadline=240):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.decomposition import PCA
    out={}; path=f"{ART}/models.pkl"
    m=pickle.load(open(path,"rb")) if os.path.exists(path) else {}
    if "text" not in m:
        t0=time.perf_counter(); X,y=G.train_texts(6000)
        vec=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=3,sublinear_tf=True,max_features=150000)
        lr=LogisticRegression(C=20,max_iter=500).fit(vec.fit_transform(X),y)
        m["text"]=(vec,lr); m["train_text_X"]=X; m["train_text_y"]=y; m["t_train_text"]=time.perf_counter()-t0
        pickle.dump(m,open(path,"wb")); print("text model trained",round(m["t_train_text"],1),"s")
    # thumbnail model: render scans (resumable)
    tp=f"{ART}/thumbs.npz"; T0=time.perf_counter()
    feats,labs=(list(np.load(tp)["X"]),list(np.load(tp)["y"])) if os.path.exists(tp) else ([],[])
    per=45
    while len(feats)<per*15 and time.perf_counter()-T0<deadline:
        cls=CLASSES[len(feats)%15]; bl,_=G.make_blocks(cls)
        pg=G.render_page(bl,cls); pg=G.clutter(pg) if G.R.random()<.3 else pg; img=G.degrade(pg,G.pick_level())
        feats.append(thumb_feat(img)); labs.append(C[cls])
    np.savez(tp,X=np.array(feats),y=np.array(labs)); print("thumb train imgs",len(feats))
    if len(feats)>=per*15 and "thumb" not in m:
        t0=time.perf_counter(); X=np.array(feats); y=np.array(labs)
        pca=PCA(60,random_state=0).fit(X); tl=LogisticRegression(C=5,max_iter=800).fit(pca.transform(X),y)
        m["thumb"]=(pca,tl); m["t_train_thumb"]=time.perf_counter()-t0+m.get("t_render",0)
        m["t_render_thumbs"]=None; pickle.dump(m,open(path,"wb")); print("thumb model trained")
    return m

# ------------------------------------------------------------------ cache stage outputs for a split (resumable)
def build_cache(split, deadline=240):
    m=pickle.load(open(f"{ART}/models.pkl","rb")); pca,tl=m["thumb"]
    rows=json.load(open(os.path.join(BUCKET, f"{split}.json"))); cp=f"{ART}/cache_{split}.json"
    cache=json.load(open(cp)) if os.path.exists(cp) else {}
    T0=time.perf_counter(); done=0
    for r in rows:
        if r["path"] in cache: continue
        if time.perf_counter()-T0>deadline: break
        fmt,path,tz=r["fmt"],r["path"],0.0
        if fmt=="zip":                                   # unwrap the archive, then treat the largest member as the document
            import zipfile,tempfile; t0=time.perf_counter(); z=zipfile.ZipFile(path); nm=max(z.infolist(),key=lambda i:i.file_size).filename
            td=tempfile.mkdtemp(); path=z.extract(nm,td); fmt={"pdf":"pdf_text","jpg":"jpg","docx":"docx","txt":"txt"}[nm.rsplit(".",1)[-1]]; tz=time.perf_counter()-t0
        e={"fmt":r["fmt"]}
        if fmt in ("jpg","png","tiff"): e["route"]="scan"; e["t_extract"]=tz
        else:
            tx,ts=run_digital(path,fmt); e["t_extract"]=ts+tz
            e["route"]="scan" if (fmt in("pdf_text","pdf_scan") and len(tx.strip())<30) else "digital"
            if e["route"]=="digital": e["text"]=tx
        if e["route"]=="scan":
            img,tl_=load_scan_image(path,fmt); e["t_load"]=tl_
            t0=time.perf_counter(); p=tl.predict_proba(pca.transform(thumb_feat(img).reshape(1,-1)))[0]; e["t_thumb"]=time.perf_counter()-t0
            e["thumb_p"]=[float(x) for x in p]
            tx,to=run_ocr(img,0.28); e["text_a"]=tx[:6000]; e["t_ocr_a"]=to       # stage A: shallow read (top 28%)
            tx,to=run_ocr(img,0.55); e["text"]=tx[:6000]; e["t_ocr"]=to          # stage B: deeper read (top 55%)
        cache[r["path"]]=e; done+=1
    json.dump(cache,open(cp,"w")); print(split,"cached",len(cache),"/",len(rows),f"(+{done})"); return len(cache)==len(rows)

# ------------------------------------------------------------------ rules (validated automatically)
CANDIDATE_RULES=[
 (r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9]Z[0-9A-Z]\b","GST Registration/Return"),
 (r"form\s+gstr|gst\s+reg-06|registration certificate","GST Registration/Return"),
 (r"memorandum of association|articles of association|certificate of incorporation","Company Constitution & BR"),
 (r"resolved that","Company Constitution & BR"),
 (r"secondary school examination|\(class x\)","Class 10 Marksheet"),
 (r"senior school certificate|\(class xii\)|higher secondary","Class 12 Marksheet"),
 (r"balance sheet as at|profit and loss for the year","Audited Financial Statements"),
 (r"credit card statement|minimum amount due|card statement","Credit Card Statement"),
 (r"pay\s?slip|salary slip","Salary Slip"),
 (r"sale deed|valuation report|encumbrance certificate","Property & Collateral"),
 (r"driving licence","Proof of Identity"),
 (r"permanent account number","Proof of Identity"),
 (r"election commission of india|elector's","Proof of Address"),
 (r"statement of account","Bank Statement"),
 (r"credit card application","Credit Card Application"),
 (r"loan application","Loan Application"),
 (r"income tax return|\bitr-","ITR"),
 (r"\b[A-J]{5}\d{4}[A-H]\b","Proof of Identity"),   # bare PAN number: expected to fail validation (appears in many forms)
]
class Rules:
    def __init__(self): self.active=[]; self.report=[]
    def fit(self, texts, ys, min_prec=0.99, min_support=15):
        for pat,lab in CANDIDATE_RULES:
            rx=re.compile(pat,re.I); fired=[i for i,tx in enumerate(texts) if rx.search(tx)]
            prec=np.mean([CLASSES[ys[i]]==lab for i in fired]) if fired else 0.0
            ok=len(fired)>=min_support and prec>=min_prec
            self.report.append((lab,pat[:38],len(fired),round(float(prec),3),"KEEP" if ok else "DROP"))
            if ok: self.active.append((rx,lab))
    def __call__(self, tx):
        hits={lab for rx,lab in self.active if rx.search(tx)}
        return C[hits.pop()] if len(hits)==1 else None

# ------------------------------------------------------------------ cascade
class ReviewOnly:
    """No live LLM is configured. Abstain rather than use ground truth as a prediction."""
    def __call__(self, text):
        return None

class Cascade:
    def __init__(self, models, rules, thr, thumb_cfg, thr_a=(0.97,0.99), use_thumb=True, use_rules=True, progressive=True, llm=None):
        self.vec,self.lr=models["text"]; self.rules=rules; self.thr=np.array(thr); self.thumb_cfg=thumb_cfg; self.thr_a=thr_a
        self.use_thumb,self.use_rules,self.progressive=use_thumb,use_rules,progressive; self.llm=llm or ReviewOnly()
    def _attempt(self, text, delta, stage_a):
        """rules -> LR. returns (pred|None, stage, seconds_lr, probs)"""
        if self.use_rules:
            k=self.rules(text)
            if k is not None: return k,"S3-rules",0.0,None
        t0=time.perf_counter(); pr=self.lr.predict_proba(self.vec.transform([text]))[0]; dt=time.perf_counter()-t0
        k=int(pr.argmax()); crit=CLASSES[k] in CRITICAL
        base=(self.thr_a[1] if crit else self.thr_a[0]) if stage_a else self.thr[k]
        t_eff=min(max(base+(max(delta,0.0) if crit else delta),0.5),0.995)   # critical bars are never loosened below validated level
        return (k if pr[k]>=t_eff else None),"S4-lr",dt,pr
    def classify(self, row, e, delta=0.0, llm_noncrit_ok=True):
        cost=STORAGE_RS; br={"storage":STORAGE_RS}
        def ch(k,sec): nonlocal cost; c=rs(sec); cost+=c; br[k]=br.get(k,0)+c
        ch("extract",e["t_extract"]); pr=None
        if e["route"]=="digital": texts=[e["text"]]
        else:
            ch("load",e["t_load"]); texts=None
            if self.use_thumb:
                ch("thumb",e["t_thumb"]); p=np.array(e["thumb_p"]); k=int(p.argmax()); tt=self.thumb_cfg["t"]+0.5*min(delta,0.0)   # over budget -> thumbnail bar relaxes
                if k in self.thumb_cfg["classes"] and p[k]>=max(tt,0.6): return k,cost,"S1-thumb",br
        steps=[("a",e.get("text_a")),("b",e.get("text"))] if (e["route"]=="scan" and self.progressive) else [("b",e.get("text") if e["route"]=="scan" else texts[0])]
        text=""
        for tag,text in steps:
            if e["route"]=="scan": ch("ocr",e["t_ocr_a"] if tag=="a" else e["t_ocr"])
            if tag=="b" and len((text or "").strip())<20: return -1,cost,"S6-human",br      # nothing readable: do not pay an LLM to guess
            k,st,dt,pr=self._attempt(text,delta,stage_a=(tag=="a")); ch("lr",dt)
            if k is not None: return k,cost,st,br
            if tag=="a" and delta<=-0.15 and pr is not None:                      # running hot: skip the deeper OCR read for non-critical scans
                kk=int(pr.argmax())
                if CLASSES[kk] not in CRITICAL and pr[kk]>=0.5: return kk,cost,"S4-lr",br
        crit_k = pr is not None and any(CLASSES[j] in CRITICAL for j in np.argsort(-pr)[:2])
        if llm_noncrit_ok or crit_k:
            # A real, separately configured callback may return a class index or None.
            # Only text is passed: labels and synthetic metadata are never model inputs.
            # Default ReviewOnly makes no API call and incurs no token charge.
            if not isinstance(self.llm, ReviewOnly):
                ntok=PROMPT_OVERHEAD_TOK+len(text[:1500])/3.6
                c=ntok*LLM_IN+8*LLM_OUT; cost+=c; br["llm"]=c
                out=self.llm(text[:1500])
                if out is not None and isinstance(out,(int,np.integer)) and 0<=out<15:
                    return int(out),cost,"S5-llm",br
        return -1,cost,"S6-human",br

def _best_global(P,Y,rule_fn,target,grid):
    pred=P.argmax(1); conf=P.max(1)
    for g in grid:
        acc=rule_fn(pred)&(conf>=g)
        if acc.sum()>=8 and (Y[acc]==pred[acc]).mean()>=target: return round(float(g),2)
    return 0.99

def calibrate(models, rules, val_rows, val_cache, p_noncrit=0.98, p_crit=0.99):
    """thresholds from VALIDATION precision targets: per-class for the deep read, one global pair for the shallow read;
    thumbnail acceptance only for non-critical classes whose validation precision >= 0.99."""
    vec,lr=models["text"]; P=[];Y=[];PA=[];YA=[]
    for r in val_rows:
        e=val_cache[r["path"]]
        if rules(e["text"]) is None: P.append(lr.predict_proba(vec.transform([e["text"]]))[0]); Y.append(r["label"])
        if e["route"]=="scan" and rules(e["text_a"]) is None: PA.append(lr.predict_proba(vec.transform([e["text_a"]]))[0]); YA.append(r["label"])
    P=np.array(P);Y=np.array(Y); pred=P.argmax(1); conf=P.max(1); thr=[]
    for k in range(15):
        target=p_crit if CLASSES[k] in CRITICAL else p_noncrit; sel=pred==k; t=None
        for g in np.arange(0.50,0.995,0.01):
            acc=sel&(conf>=g)
            if acc.sum()>=4 and (Y[acc]==k).mean()>=target: t=g; break
        thr.append(0.97 if t is None else round(float(t),2))
    PA=np.array(PA);YA=np.array(YA); critset=np.array([CLASSES[i] in CRITICAL for i in range(15)]); grid=np.arange(0.5,0.995,0.01)
    thr_a=(_best_global(PA,YA,lambda p:~critset[p],p_noncrit,grid), _best_global(PA,YA,lambda p:critset[p],p_crit,grid))
    TP=[];TY=[]
    for r in val_rows:
        e=val_cache[r["path"]]
        if e["route"]=="scan": TP.append(e["thumb_p"]); TY.append(r["label"])
    TP=np.array(TP);TY=np.array(TY); tp=TP.argmax(1); tc=TP.max(1); good=[]; best_t=0.99
    for t in (0.90,0.95,0.98,0.99):
        ok=[]
        for k in range(15):
            if CLASSES[k] in CRITICAL or k in (C["Class 10 Marksheet"],C["Class 12 Marksheet"]): continue
            sel=(tp==k)&(tc>=t)
            if sel.sum()>=5 and (TY[sel]==k).mean()>=0.99: ok.append(k)
        if len(ok)>=len(good): good=ok; best_t=t
    return thr, {"classes":set(good),"t":best_t}, thr_a

def run_stream(cascade, rows, cache, ctrl=None, batch=40, N_total=N_TOTAL, delta0=0.0):
    """process documents in order; checksum dedupe; optional budget controller. Returns arrays + trace."""
    seen={}; preds=[]; costs=[]; stages=[]; brs=[]; trace=[]; delta=delta0; llm_ok=True; bs=0; bc=0.0; cum=0.0; n=0
    for r in rows:
        if r["sha256"] in seen: pred,cost,stage,br=seen[r["sha256"]],0.0,"S0-dedupe",{}
        else:
            pred,cost,stage,br=cascade.classify(r,cache[r["path"]],delta,llm_ok and delta>-0.10); seen[r["sha256"]]=pred   # over budget: non-critical LLM escalations go to humans
        preds.append(pred); costs.append(cost); stages.append(stage); brs.append(br); cum+=cost; n+=1; bc+=cost; bs+=1
        if ctrl and bs==batch:
            proj=cum/n; err=(proj-ctrl["target"])/ctrl["target"]               # running average vs target (>0 = running hot)
            if err>0.01: delta=max(delta-min(0.12,1.5*err),-0.30)               # over: relax bars quickly (critical bars are never loosened in classify())
            elif err<-0.05: delta=min(delta+0.03,0.0)                             # back on pace: recover toward the validated bars
            llm_ok = not (cum/n*N_total*0.9 > ctrl["cap_total"]*0.97)          # hard guard: projected spend would breach cap
            trace.append(dict(n=n,batch_cost=bc/bs,cum_cost=cum/n,delta=delta,llm=llm_ok)); bs=0; bc=0.0
    return np.array(preds),np.array(costs),np.array(stages),brs,trace
