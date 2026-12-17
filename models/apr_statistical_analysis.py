"""Analyze existing APR experiment outputs without training or inference.

Run from the models directory:
    python apr_statistical_analysis.py --root . --out statistical_results
Optional OCR of the existing confusion-matrix PNGs (requires Tesseract and Pillow):
    python apr_statistical_analysis.py --root . --out statistical_results --ocr
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, kendalltau, spearmanr, studentized_range

SCALES = {1000:"first_1k_for_test", 20000:"first_20k", 50000:"first_50k",
          100000:"first_100k", 150000:"first_150k", 200000:"first_200k", 250000:"first_250k"}
NAMES = {"dbmdz/bert-base-turkish-cased":"Turkish BERT",
         "bert-base-multilingual-cased":"Multilingual BERT", "xlm-roberta-base":"XLM-RoBERTa",
         "distilbert-base-multilingual-cased":"DistilBERT", "google/electra-base-discriminator":"ELECTRA",
         "microsoft/deberta-v3-base":"DeBERTa-v3", "albert-base-v2":"ALBERT",
         "bert-base-uncased":"BERT-base", "SPT_TR":"SPT-TR", "BERT_BiLSTM":"BERT-BiLSTM",
         "BERT_CNN":"BERT-CNN", "BERT_Transformer":"BERT-Transformer",
         "BERT_CNN_LSTM":"BERT-CNN-LSTM"}
LABELS = ["O","COMMA","PERIOD","QUESTION"]
METRICS = ["test_accuracy","test_precision","test_recall","test_f1"]

def read_stats(path, nominal):
    s = path.read_text(encoding="utf-8")
    d = {"nominal_corpus_size":nominal}
    for key, regex in {"actual_corpus_size":r"Total Samples:\s*(\d+)",
                       "words":r"Total Words:\s*(\d+)",
                       "target_punctuation_count":r"Total Punctuation Marks:\s*(\d+)",
                       "train":r"Train Set Samples:\s*(\d+)",
                       "validation":r"Validation Set Samples:\s*(\d+)",
                       "test":r"Test Set Samples:\s*(\d+)"}.items():
        m = re.search(regex,s)
        if not m: raise ValueError(f"{path}: missing {key}")
        d[key]=int(m[1])
    if d["actual_corpus_size"] != d["train"]+d["validation"]+d["test"]:
        raise ValueError(f"{path}: partition totals inconsistent")
    return d

def cm_metrics(cm):
    tp=cm.diagonal().astype(float)
    row=cm.sum(axis=1); col=cm.sum(axis=0)
    precision=np.divide(tp,col,out=np.zeros(4),where=col!=0)
    recall=np.divide(tp,row,out=np.zeros(4),where=row!=0)
    f1=np.divide(2*tp,row+col,out=np.zeros(4),where=(row+col)!=0)
    if row.sum()==0: raise ValueError("empty confusion matrix")
    return dict(test_accuracy=tp.sum()/row.sum(), test_precision=np.average(precision,weights=row),
                test_recall=np.average(recall,weights=row), test_f1=np.average(f1,weights=row),
                macro_f1=f1.mean(), punctuation_macro_f1=f1[1:].mean(),
                evaluated_positions=int(row.sum())), precision,recall,f1,row,col

def ocr_matrix(path):
    # The supplied seaborn PNGs use a fixed 8 x 6 inch canvas; crop cell centers.
    from PIL import Image, ImageOps
    im=Image.open(path).convert("L")
    w,h=im.size
    # coordinates measured on the supplied 2400 x 1800 PNG, scaled to image size
    tile=Image.new("L",(4*340,4*95),255)
    for i,y in enumerate([357,717,1077,1437]):
        for j,x in enumerate([395,831,1266,1702]):
            b=tuple(round(v*scale) for v,scale in zip((x-155,y-43,x+155,y+43),(w/2400,h/1800,w/2400,h/1800)))
            c=im.crop(b).resize((310,86))
            if np.median(np.asarray(c))<128: c=ImageOps.invert(c)
            tile.paste(ImageOps.autocontrast(c),(j*340,i*95))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"matrix.png"; tile.save(p)
        res=subprocess.run(["tesseract",str(p),"stdout","--psm","6","-c","tessedit_char_whitelist=0123456789 "],
                           capture_output=True,text=True,check=True)
    rows=[re.findall(r"\d+",line) for line in res.stdout.splitlines() if line.strip()]
    if len(rows)!=4 or any(len(r)!=4 for r in rows):
        raise ValueError(f"OCR did not yield four rows of four counts: {res.stdout.strip()!r}")
    return np.asarray(rows,dtype=np.int64)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,default=Path("statistical_results"))
    p.add_argument("--single-dir",type=Path, help="Audit one experiment only, e.g. the extracted 250k ZIP")
    p.add_argument("--single-size",type=int,default=250000)
    p.add_argument("--ocr",action="store_true",help="Optional: read existing confusion PNGs, validate against CSV")
    p.add_argument("--matrix-csv",type=Path,help="Optional manually verified matrices, columns: nominal_corpus_size,model_id,true_label,O,COMMA,PERIOD,QUESTION")
    p.add_argument("--nominal-tests",action="store_true",help="Diagnostic only: output nominal Friedman/Nemenyi p-values, NOT valid evidence if blocks dependent")
    args=p.parse_args()
    dirs={args.single_size:args.single_dir} if args.single_dir else {s:args.root/f for s,f in SCALES.items()}
    args.out.mkdir(parents=True,exist_ok=True)
    missing=[str(d/f) for d in dirs.values() for f in ("all_models_results.csv","dataset_statistics.txt") if not (d/f).is_file()]
    if missing: raise SystemExit("Missing inputs:\n"+"\n".join(missing))
    if args.ocr and not shutil.which("tesseract") and not args.matrix_csv:
        raise SystemExit("Tesseract executable not found. Run without --ocr, or provide --matrix-csv.")
    manual=pd.read_csv(args.matrix_csv) if args.matrix_csv else None
    results=[]; splits=[]; hp=[]; audits=[]; class_rows=[]; summaries=[]; cells=[]; coverage=[]
    for size,d in dirs.items():
        st=read_stats(d/"dataset_statistics.txt",size); splits.append(st)
        df=pd.read_csv(d/"all_models_results.csv")
        if df.model.duplicated().any() or set(df.model)!=set(NAMES):
            raise ValueError(f"{d}: expected exactly the 13 known models, found {list(df.model)}")
        for m in METRICS:
            df[m]=pd.to_numeric(df[m],errors="raise")
            if not df[m].between(0,1).all(): raise ValueError(f"{d}: invalid {m}")
        df=df.rename(columns={"model":"model_id"})
        df.insert(0,"nominal_corpus_size",size); df.insert(2,"model",df.model_id.map(NAMES))
        results.append(df)
        h=d/"best_hyperparameters.json"
        if h.exists():
            for mid,settings in json.loads(h.read_text()).items():
                hp.append(dict(nominal_corpus_size=size,model_id=mid,model=NAMES.get(mid,mid),**settings))
        for rec in df.to_dict("records"):
            mid=rec["model_id"]; safe=mid.replace("/","_")
            pred=d/"predictions"/f"{safe}_predictions.json"
            if pred.exists():
                try:
                    rows=json.loads(pred.read_text(encoding="utf-8"))
                    coverage.append(dict(nominal_corpus_size=size, model=rec["model"],saved_documents=len(rows),
                                         test_documents=st["test"], saved_fraction=len(rows)/st["test"]))
                except Exception as e:
                    audits.append(dict(nominal_corpus_size=size,model=rec["model"],status="prediction JSON error",detail=str(e)))
            if not args.ocr and manual is None: continue
            try:
                mat=manual[(manual.nominal_corpus_size==size)&(manual.model_id==mid)] if manual is not None else None
                if mat is not None and len(mat):
                    if len(mat)!=4 or set(mat.true_label)!=set(LABELS): raise ValueError("manual matrix must have exactly four labeled rows")
                    raw=mat.set_index("true_label").loc[LABELS,LABELS].to_numpy(dtype=float)
                    if not np.isfinite(raw).all() or (raw<0).any() or (raw%1!=0).any(): raise ValueError("non-integer or negative matrix counts")
                    cm=raw.astype(np.int64); source="manual"
                elif args.ocr:
                    cm=ocr_matrix(d/"visuals"/f"confusion_matrix_{safe}.png"); source="OCR"
                else: raise ValueError("no manual confusion matrix supplied")
                summary,pr,rc,f1,row,col=cm_metrics(cm)
                errors={m:abs(summary[m]-rec[m]) for m in METRICS}
                if max(errors.values())>5e-9:
                    raise ValueError(f"matrix disagrees with original CSV metrics: {errors}")
                base=dict(nominal_corpus_size=size,model_id=mid,model=rec["model"])
                summaries.append(dict(**base,**summary,source=source))
                for i,l in enumerate(LABELS):
                    cells.append(dict(nominal_corpus_size=size,model_id=mid,true_label=l,**dict(zip(LABELS,cm[i]))))
                    class_rows.append(dict(**base,label=l,precision=pr[i],recall=rc[i],f1=f1[i],
                                           support=int(row[i]),predicted_count=int(col[i])))
                audits.append(dict(nominal_corpus_size=size,model=rec["model"],status="validated",detail=source))
            except Exception as e:
                audits.append(dict(nominal_corpus_size=size,model=rec["model"],status="not validated",detail=str(e)))
    all_df=pd.concat(results,ignore_index=True)
    def save(x,name):
        if isinstance(x,list) and not x: return
        pd.DataFrame(x).to_csv(args.out/name,index=False)
    save(all_df,"all_results_long.csv"); save(splits,"actual_dataset_splits.csv"); save(hp,"best_hyperparameters_all.csv")
    save(coverage,"predictions_coverage.csv"); save(audits,"matrix_audit.csv")
    save(summaries,"macro_f1_results.csv"); save(class_rows,"per_class_metrics.csv"); save(cells,"validated_confusion_matrices.csv")
    pivot=all_df.pivot(index="nominal_corpus_size",columns="model",values="test_f1").sort_index()
    pivot.to_csv(args.out/"weighted_f1_by_size.csv")
    if len(pivot)>1:
        ranks=pivot.rank(axis=1,ascending=False,method="average")
        ranks.to_csv(args.out/"ranks_by_size.csv")
        rank_summary=pd.DataFrame({"mean_rank":ranks.mean(),"best_observed_f1":pivot.max(),"best_corpus_size":pivot.idxmax(),
                                  "f1_at_largest":pivot.iloc[-1],"gain_first_to_last":pivot.iloc[-1]-pivot.iloc[0]})
        rank_summary.sort_values("mean_rank").to_csv(args.out/"mean_ranks.csv")
        actual_sizes=np.array([s["actual_corpus_size"] for s in sorted(splits,key=lambda x:x["nominal_corpus_size"])])
        if np.any(np.diff(actual_sizes)<=0): raise ValueError("Actual corpus sizes not strictly increasing")
        rho=[]
        for m in pivot.columns:
            y=pivot[m].to_numpy()
            r=spearmanr(actual_sizes,y).statistic if len(y)>2 else np.nan
            t=kendalltau(actual_sizes,y).statistic
            rho.append(dict(model=m,spearman_rho=r,kendall_tau_b=t))
        save(rho,"rank_correlations_descriptive.csv")
        pivot.diff().iloc[1:].to_csv(args.out/"incremental_f1_gains.csv")
        # Tie-corrected Kendall W, derived from Friedman's Q, used descriptively.
        q,pval=friedmanchisquare(*(pivot[m] for m in pivot.columns))
        n,k=pivot.shape
        report={"conditions":n,"models":k,"kendall_W_descriptive":float(q/(n*(k-1))),
                "warning":"Conditions are different sizes from a common corpus, potentially dependent; these are descriptive comparisons, not independent replicated experiments."}
        if args.nominal_tests:
            report.update(nominal_friedman_Q=float(q),nominal_friedman_p=float(pval),
                          warning_nominal="Diagnostic only; do not report these p-values as confirmatory without establishing independent blocks and valid small-sample inference.")
            mr=ranks.mean(); names=list(mr.index)
            denom=np.sqrt(k*(k+1)/(6*n))
            # Conventional Nemenyi asymptotic studentized-range approximation.
            pairs=[]
            for i,a in enumerate(names):
                for b in names[i+1:]:
                    diff=abs(mr[a]-mr[b])
                    pairs.append(dict(model_a=a,model_b=b,mean_rank_difference=diff,
                                      nominal_p=studentized_range.sf(np.sqrt(2)*diff/denom,k,np.inf)))
            save(pairs,"nominal_nemenyi_DIAGNOSTIC_ONLY.csv")
        (args.out/"ranking_summary.json").write_text(json.dumps(report,indent=2))
    print(f"Finished. {len(all_df)} model-condition rows; {len(summaries)} validated full-test confusion matrices.")
    if args.ocr or manual is not None:
        print("Inspect matrix_audit.csv; never treat failed OCR as a valid result.")
    print(f"Outputs: {args.out.resolve()}")

if __name__=="__main__": main()

