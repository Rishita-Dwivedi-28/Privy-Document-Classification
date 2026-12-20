import json, pickle, numpy as np, random, time
from sklearn.metrics import f1_score, recall_score, precision_score
import docpipe as D
from docpipe import CLASSES, CRITICAL, C, PRIOR, rs
ART=D.ART

def load():
    m=pickle.load(open(f"{ART}/models.pkl","rb"))
    L=lambda n:json.load(open(f"{D.BUCKET}/{n}.json")); C_=lambda n:json.load(open(f"{ART}/cache_{n}.json"))
    val=L("val")+L("val_x"); test=L("test")+L("test_x"); vc={**C_("val"),**C_("val_x")}; tc={**C_("test"),**C_("test_x")}
    rules=D.Rules(); texts=m["train_text_X"]+[vc[r["path"]]["text"] for r in val]; ys=m["train_text_y"]+[r["label"] for r in val]
    rules.fit(texts,ys)
    thr,thumb,thr_a=D.calibrate(m,rules,val,vc)
    return dict(m=m,val=val,test=test,vc=vc,tc=tc,rules=rules,thr=thr,thumb=thumb,thr_a=thr_a)

def metrics(rows,preds,costs,stages):
    st0=np.array(stages); keep=st0!="S0-dedupe"; dup_share=float(1-keep.mean()); cpd_all=float(np.mean(costs))
    rows=[r for r,k in zip(rows,keep) if k]; preds=np.array(preds)[keep]; costs=np.array(costs)[keep]; stages=st0[keep]     # score UNIQUE documents only
    y=np.array([r["label"] for r in rows]); p=np.array(preds); alt=np.array([r.get("alt",-1) for r in rows]); y=y  # canonical single-label evaluation
       # both-sides-on-one-scan pages accept either label
    auto=p>=0; ps=np.where(auto,p,-1)
    f1s=f1_score(y,ps,average="macro",labels=range(15),zero_division=0)
    f1a=f1_score(y[auto],p[auto],average="macro",labels=range(15),zero_division=0)
    rec=recall_score(y,ps,average=None,labels=range(15),zero_division=0)
    prec=precision_score(y[auto],p[auto],average=None,labels=range(15),zero_division=0)
    crit=[C[c] for c in CRITICAL]; st=np.array(stages)
    return dict(f1_strict=float(f1s),f1_auto=float(f1a),rec=rec,prec=prec,crit_min=float(rec[crit].min()),crit_mean=float(rec[crit].mean()),
                cpd=float(np.mean(costs)),cpd_all=cpd_all,dup_share=dup_share,human=float((~auto).mean()),coverage=float(auto.mean()),
                mix={s:float((st==s).mean()) for s in ["S0-dedupe","S1-thumb","S3-rules","S4-lr","S5-llm","S6-human"]})

def boot_ci(rows,preds,n=300,seed=0):
    r=np.random.default_rng(seed); y=np.array([x["label"] for x in rows]); p=np.array(preds); alt=np.array([x.get("alt",-1) for x in rows]); y=y  # canonical single-label evaluation
    ps=np.where(p>=0,p,-1); out=[]
    for _ in range(n):
        i=r.integers(0,len(y),len(y)); out.append(f1_score(y[i],ps[i],average="macro",labels=range(15),zero_division=0))
    return float(np.percentile(out,2.5)),float(np.percentile(out,97.5))

def make_cascade(S,**kw):
    return D.Cascade(S["m"],S["rules"],S["thr"],S["thumb"],thr_a=S["thr_a"],**kw)

def run_all(live=False, max_calls=50):
    S=load(); test=S["test"]; res={}
    print("RULE VALIDATION (precision on train+val; keep >=0.99)"); [print("  ",x) for x in S["rules"].report]
    print("LR thresholds:",dict(zip([c[:10] for c in CLASSES],S["thr"]))); print("Shallow-OCR thresholds (noncrit, crit):",S["thr_a"]); print("Thumbnail accepts:",[CLASSES[k] for k in S["thumb"]["classes"]],"t=",S["thumb"]["t"])
    from inference import GroqStage
    stage=GroqStage(max_calls) if live else None
    casc=make_cascade(S,llm=stage); preds,costs,stages,brs,_=D.run_stream(casc,test,S["tc"])
    res["inference"]={"enabled":live,"calls":stage.calls if stage else 0,"failures":stage.failures if stage else 0,"usage":stage.usage if stage else [],"model":stage.model if stage else None}
    res["inference"]["rate_card_rs"]=sum(x["rate_card_rs"] for x in stage.usage) if stage else 0
    base=metrics(test,preds,costs,stages); _k=np.array(stages)!="S0-dedupe"; lo,hi=boot_ci([r for r,k in zip(test,_k) if k],np.array(preds)[_k]); base["ci"]=(lo,hi); res["base"]=base
    print(f"\nBASE  macroF1(strict)={base['f1_strict']:.3f} [95% CI {lo:.3f}-{hi:.3f}]  F1(auto only)={base['f1_auto']:.3f}  critical recall min/mean={base['crit_min']:.3f}/{base['crit_mean']:.3f}")
    print(f"      cost/doc Rs{base['cpd']:.5f}  human={base['human']:.2%}  coverage={base['coverage']:.2%}\n      mix={ {k:round(v,3) for k,v in base['mix'].items()} }")
    for i,c in enumerate(CLASSES): print(f"      {c:30s} recall={base['rec'][i]:.3f} precision={base['prec'][i]:.3f} {'*' if c in CRITICAL else ''}")
    # stress slices
    y=np.array([r["label"] for r in test]); pa=np.array(preds); sl={}; _alt=np.array([r.get("alt",-1) for r in test]); y=y  # canonical labels
    for nm,f in [("seen wording (shift=0)",lambda r:r["shift"]==0),("UNSEEN wording (shift=1)",lambda r:r["shift"]==1),("clean scans (good)",lambda r:r["level"]=="good"),
                 ("flatbed scans (good/fair/poor)",lambda r:r["level"] in ("good","fair","poor")),("phone photos",lambda r:r["level"]=="phone"),("photocopies / faded",lambda r:r["level"] in ("photocopy","faded")),("unreadable pages",lambda r:r.get("unreadable",0)==1),("two-sided ID/address pages",lambda r:r.get("alt",-1)>=0),("ambiguous pages (continuation / no title+foreign text)",lambda r:r["amb"]==1),("digital files",lambda r:r["level"]==""),("all scans",lambda r:r["level"]!="")]:
        idx=[i for i,r in enumerate(test) if f(r) and _k[i]]; yy=y[idx]; pp=np.where(pa[idx]>=0,pa[idx],-1)
        sl[nm]=(len(idx),float((yy==pp).mean()),float(f1_score(yy,pp,average="macro",labels=sorted(set(yy)),zero_division=0)))
    res["slices"]=sl; print("\nSTRESS SLICES (n, accuracy, macroF1):"); [print(f"  {k:60s} n={v[0]:4d} acc={v[1]:.3f} F1={v[2]:.3f}") for k,v in sl.items()]
    # by format
    fm={}
    for r,c,s in zip(test,costs,stages):
        if s!="S0-dedupe": fm.setdefault(r["fmt"],[]).append(c)
    res["by_fmt"]={k:float(np.mean(v)) for k,v in fm.items()}; print("cost/doc by format:",{k:round(v,5) for k,v in res["by_fmt"].items()})
    # unique-doc per-class cost & human rate (for prior-weighted projection)
    pc={};ph={}
    for r,c,s,p in zip(test,costs,stages,preds):
        if s=="S0-dedupe": continue
        pc.setdefault(r["label"],[]).append(c); ph.setdefault(r["label"],[]).append(p<0)
    cpd_w=sum(PRIOR[k]*np.mean(pc[k]) for k in range(15)); hum_w=sum(PRIOR[k]*np.mean(ph[k]) for k in range(15)); res["cpd_weighted"]=float(cpd_w); res["human_weighted"]=float(hum_w)
    # ---- FORMAT-weighted projection using the brief's manifest shares (PDF 45%, JPG 18%, TIFF 10%, DOCX 8%, PNG 6%, EML/MSG 5%, XLSX 4%, TXT 2%, PPTX 1.5%, Other 0.5%)
    MAN={"pdf_text":.45*.75,"pdf_scan":.45*.25,"jpg":.18,"tiff":.10,"docx":.08,"png":.06,"eml":.04,"msg":.01,"xlsx":.04,"txt":.02,"pptx":.015,"rtf":.005/3,"csv":.005/3,"zip":.005/3}
    bf={}
    for r,c_,b_,s_,p_ in zip(test,costs,brs,stages,preds):
        if s_=="S0-dedupe": continue
        d_=bf.setdefault(r["fmt"],{"n":0,"cost":0.0,"human":0,"br":{}}); d_["n"]+=1; d_["cost"]+=c_; d_["human"]+=int(p_<0)
        for k_,v_ in b_.items(): d_["br"][k_]=d_["br"].get(k_,0)+v_
    cpd_fw=sum(w*bf[f]["cost"]/bf[f]["n"] for f,w in MAN.items()); hum_fw=sum(w*bf[f]["human"]/bf[f]["n"] for f,w in MAN.items())
    keys_=sorted({k_ for d_ in bf.values() for k_ in d_["br"]}); comp_fw={k_:sum(w*bf[f]["br"].get(k_,0)/bf[f]["n"] for f,w in MAN.items()) for k_ in keys_}
    res["fmt_counts"]={f:bf[f]["n"] for f in bf}; res["cpd_fw"]=float(cpd_fw); res["human_fw"]=float(hum_fw); res["comp_fw"]={k:float(v) for k,v in comp_fw.items()}
    print(f"FORMAT-weighted (brief's manifest): Rs{cpd_fw:.6f}/unique doc, human {hum_fw:.2%}  | class-weighted cross-check Rs{cpd_w:.6f}"); print("unique docs per format in test:",res["fmt_counts"])
    # component breakdown (unique docs, prior weighted)
    comp={}
    for r,b,s in zip(test,brs,stages):
        if s=="S0-dedupe": continue
        for k,v in b.items(): comp.setdefault(k,np.zeros(15))[r["label"]]+=v
    cnt=np.array([len(pc[k]) for k in range(15)]); res["comp"]={k:float(sum(PRIOR[j]*comp[k][j]/cnt[j] for j in range(15))) for k in comp}
    print("per-doc cost components (prior-weighted, Rs):",{k:round(v,6) for k,v in res["comp"].items()})
    # ---- ablations
    ab={}
    for nm,kw in [("no thumbnail",dict(use_thumb=False)),("no rules",dict(use_rules=False)),("no thumbnail & no rules",dict(use_thumb=False,use_rules=False))]:
        c2=make_cascade(S,**kw); p2,c2c,s2,_,_=D.run_stream(c2,test,S["tc"]); mm=metrics(test,p2,c2c,s2); ab[nm]=(mm["f1_strict"],mm["crit_min"],mm["cpd_all"],mm["human"])
    # no dedupe
    t2=[{**r,"sha256":r["path"]} for r in test]; p2,c2c,s2,_,_=D.run_stream(make_cascade(S),t2,S["tc"]); mm=metrics(test,p2,c2c,s2); ab["no checksum dedupe"]=(mm["f1_strict"],mm["crit_min"],mm["cpd"],mm["human"])
    # naive: OCR everything incl. digital would need extra; "LLM on everything" cost:
    ntok=np.mean([D.PROMPT_OVERHEAD_TOK+len(S["tc"][r["path"]].get("text",""))/3.6 for r in test]); llm_all=(ntok*D.LLM_IN+8*D.LLM_OUT)
    ab["LLM on every doc (no cascade)"]=(None,None,llm_all+base["cpd_all"]*0.4,None)
    ab["BASE cascade (for comparison)"]=(base["f1_strict"],base["crit_min"],base["cpd_all"],base["human"])
    res["ablation"]=ab; print("\nABLATIONS (F1strict, crit_min, Rs/doc, human):"); [print("  ",k,[None if v is None else round(float(v),6) for v in x]) for k,x in ab.items()]
    print(f"LLM-on-every-document would cost ~Rs{llm_all*D.N_TOTAL:,.0f} (+OCR) for 5M docs")
    # ---- headroom mode: spend unused budget on extra verification (raise every acceptance bar by +0.30 -> more LLM checks)
    hd={}
    for dl in (0.0,0.15,0.30,0.45):
        p2,c2c,s2,_,_=D.run_stream(make_cascade(S),test,S["tc"],delta0=dl); mm=metrics(test,p2,c2c,s2); hd[dl]=(mm["f1_strict"],mm["crit_min"],mm["cpd"],mm["mix"]["S5-llm"],mm["human"])
    res["headroom"]=hd; print("\nHEADROOM MODE (delta -> F1, critmin, Rs/doc, LLM share, human):",{k:tuple(round(x,5) for x in v) for k,v in hd.items()})
    # Default is review-only: no oracle or simulated LLM predictions.
    res["llm_evaluation"]="Integrated inference enabled" if live else "Inference disabled; unresolved documents sent to review."
    # ---- controller demo: random stream with a burst of hard scans in the middle; target set between floor and natural spend
    uniq=[{**r,"sha256":r["path"]} for r in test if "dup_of" not in r]; rg=random.Random(9); rg.shuffle(uniq)
    hardset=[r for r in uniq if r["level"] in ("fair","poor","phone","photocopy","faded","illegible") or r["amb"]]; rest=[r for r in uniq if not (r["level"] in ("fair","poor","phone","photocopy","faded","illegible") or r["amb"])]
    k1=int(len(rest)*.4); stream=rest[:k1]+hardset+rest[k1:]
    nat=D.run_stream(make_cascade(S),stream,S["tc"]); 
    floor_c=make_cascade(S); flo=[floor_c.classify(r,S["tc"][r["path"]],-0.30,False) for r in stream]; floor=float(np.mean([x[1] for x in flo]))
    natc=float(np.mean(nat[1])); target=floor+0.5*(natc-floor)
    ctl=D.run_stream(make_cascade(S),stream,S["tc"],ctrl=dict(target=target,cap_total=D.CAP),batch=30)
    m_nat=metrics(stream,nat[0],nat[1],nat[2]); m_ctl=metrics(stream,ctl[0],ctl[1],ctl[2])
    res["controller"]=dict(natural_cpd=natc,floor=floor,target=target,ctrl_cpd=m_ctl["cpd"],f1_nat=m_nat["f1_strict"],f1_ctl=m_ctl["f1_strict"],crit_ctl=m_ctl["crit_min"],crit_nat=m_nat["crit_min"],
        llm_nat=m_nat["mix"]["S5-llm"],llm_ctl=m_ctl["mix"]["S5-llm"],trace=ctl[4],n=len(stream),burst=(k1,k1+len(hardset)),
        nat_trace=[float(np.mean(nat[1][max(0,i-30):i])) for i in range(30,len(stream)+1,30)])
    print(f"\nCONTROLLER (burst of hard scans mid-run): floor Rs{floor:.6f} | uncontrolled Rs{natc:.6f} | target Rs{target:.6f} | controlled Rs{m_ctl['cpd']:.6f}; macroF1 {m_nat['f1_strict']:.4f}->{m_ctl['f1_strict']:.4f}; crit_min {m_nat['crit_min']:.3f}->{m_ctl['crit_min']:.3f}")
    # ---- full-bucket projection
    dup=0.10; uniq=D.N_TOTAL*(1-dup)
    core=cpd_fw*uniq; special=0.0
    vsec=sum(e["t_extract"]+e.get("t_load",0)+e.get("t_thumb",0)+e.get("t_ocr",0) for e in S["vc"].values())
    fixed=dict(train_and_calibration=rs(S["m"]["t_train_text"]+100+vsec), bootstrap_labels_3000_docs=3000*llm_all, pilot_1pct_of_bucket=0.01*D.N_TOTAL*cpd_fw, dev_and_experiments_allowance=6000.0)
    total=core+special+sum(fixed.values())
    res["proj"]=dict(core=core,special=special,fixed=fixed,total=total,reserve=D.CAP-total,human_docs=hum_fw*uniq, human_review_cost_excluded=True)
    print(f"\nPROJECTION 5M: core Rs{core:,.0f} + special formats Rs{special:,.0f} + fixed {({k:round(v) for k,v in fixed.items()})} = Rs{total:,.0f}  ({total/D.CAP:.1%} of cap); human-review ~{hum_fw*uniq:,.0f} docs ({hum_fw:.2%})")
    # ---- sensitivity (multiplicative on measured components)
    cmp_=comp_fw; ocr=cmp_.get("ocr",0)+cmp_.get("load",0); llm=cmp_.get("llm",0); rest=sum(cmp_.values())-ocr-llm
    def proj(ocr_m=1,llm_m=1,rest_m=1,uniq_f=1-dup): return (ocr*ocr_m+llm*llm_m+rest*rest_m)*D.N_TOTAL*uniq_f+special+sum(fixed.values())
    scen={"Base (synthetic sample; projected)":proj(),"OCR 3x slower (CPU contention / bigger pages)":proj(ocr_m=3),"LLM escalation 3x (harder real data)":proj(llm_m=3),
          "LLM prompts 2x longer":proj(llm_m=2),"No duplicates in bucket":proj(uniq_f=1.0),"30% duplicates in bucket":proj(uniq_f=0.70),"All other compute 3x":proj(rest_m=3),
          "10% of docs escalate to LLM":0,"25% of docs escalate to LLM":0,"50% of docs escalate to LLM":0,
          "Everything bad at once (OCR 3x, LLM 4x, no dups, rest 3x)":proj(ocr_m=3,llm_m=4,rest_m=3,uniq_f=1.0)}
    per_llm=llm_all   # Rs per LLM call (measured tokens)
    for s_ in (10,25,50): scen[f"{s_}% of docs escalate to LLM"]=(ocr+rest)*D.N_TOTAL*(1-dup)+s_/100*per_llm*D.N_TOTAL*(1-dup)+special+sum(fixed.values())
    scen["Everything bad at once (OCR 3x, 25% LLM, no dups, rest 3x)"]=(ocr*3+rest*3)*D.N_TOTAL+0.25*per_llm*D.N_TOTAL+special+sum(fixed.values()); scen.pop("Everything bad at once (OCR 3x, LLM 4x, no dups, rest 3x)")
    res["sens"]=scen; print("\nSENSITIVITY (Rs total for 5M):"); [print(f"  {k:62s} Rs{v:,.0f}  ({v/D.CAP:.0%} of cap)") for k,v in scen.items()]
    res["thr"]=S["thr"]; res["thumb_classes"]=[CLASSES[k] for k in S["thumb"]["classes"]]; res["thumb_t"]=S["thumb"]["t"]; res["rules_report"]=S["rules"].report
    res["n_test"]=len(test); res["n_val"]=len(S["val"])
    # Token usage is observed; compute/storage remain rate-card estimates.
    n=len(test)
    llm_est=sum(b.get("llm",0.0) for b in brs)
    non_llm_est=sum(costs)-llm_est
    token_cost=res["inference"]["rate_card_rs"]
    res["prototype_report"]={
        "documents":n,"unique_documents":int(_k.sum()),
        "macro_f1_strict":base["f1_strict"],"minimum_critical_recall":base["crit_min"],
        "human_review_share_unique":base["human"],"live_inference":live,
        "observed_llm_tokens_cost_rs_at_assignment_rates":token_cost,
        "estimated_non_llm_cost_rs":float(non_llm_est),
        "combined_cost_rs":float(non_llm_est+token_cost),
        "combined_cost_per_input_document_rs":float((non_llm_est+token_cost)/n),
        "note":"LLM cost uses returned token usage and assignment rates, not invoice; other costs are estimated from cached timings and rate assumptions. Human review excluded. Failed calls may incur unobserved charges. Offline mode does not test LLM escalation."
    }
    print("PROTOTYPE REPORT:",json.dumps(res["prototype_report"],indent=2))
    json.dump(res,open(f"{ART}/results.json","w"),default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o),indent=1)
    return S,res
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--live",action="store_true"); ap.add_argument("--max-calls",type=int,default=50)
    args=ap.parse_args()
    if args.max_calls<1: ap.error("--max-calls must be positive")
    run_all(args.live,args.max_calls)
