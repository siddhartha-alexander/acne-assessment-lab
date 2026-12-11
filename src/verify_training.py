import json
from pathlib import Path
from sklearn.metrics import accuracy_score,f1_score
r=Path('outputs/acne_engineering_project');report={}
for task in ['severity','type']:
 proof=json.loads((r/'results'/f'{task}_split_proof.json').read_text());m=json.loads((r/'results'/f'{task}_hybrid_metrics.json').read_text());representation=set(proof['representation_groups']);oof=set()
 for fold in proof['folds']:
  tr,va=set(fold['fit_groups']),set(fold['oof_groups']);assert not tr&va;assert not representation&(tr|va);assert not oof&va;oof|=va
 evaluation={x['group_id'] for x in proof['all_records'] if x['assigned_split'] in ['valid','test']};assert not evaluation&(representation|oof)
 pred=m['test']['predictions'];truth=[p['source_label'] for p in pred];guess=[p['prediction'] for p in pred];assert abs(accuracy_score(truth,guess)-m['test']['accuracy'])<1e-12;assert abs(f1_score(truth,guess,labels=m['classes'],average='macro',zero_division=0)-m['test']['macro_f1'])<1e-12
 report[task]={'test_accuracy':m['test']['accuracy'],'test_macro_f1':m['test']['macro_f1'],'test_images':len(pred),'representation_stack_groups_disjoint':True,'oof_fit_prediction_groups_disjoint':True,'evaluation_groups_held_out':True,'recorded_metrics_recomputed':True,'capsule_convergence_note':'Training loss nearly constant for type branch; feature contribution not established' if task=='type' else 'Training loss decreased; clinical validity not established'}
(r/'results'/'training_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
