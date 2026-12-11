"""Literature-based GAGS worksheet; never infers grades from image predictions.
Reference: Kaya et al., Turk J Med Sci 2022;52:477-483, DOI 10.3906/sag-2011-304,
p478. This published implementation explicitly uses 39-44 for very severe.
Faculty/clinical protocol approval is not established by this code.
"""
FACTORS={'forehead':2,'right_cheek':2,'left_cheek':2,'nose':1,'chin':1,'chest_upper_back':3}
SOURCE='https://acikerisim.karatay.edu.tr/dosyalar/turkjmedsci522477_6715f7df4ee07.pdf'
def calculate_gags(grades):
 if not isinstance(grades,dict) or set(grades)!=set(FACTORS):raise ValueError('Provide exactly all six GAGS regions; missing observations cannot be treated as zero.')
 if any(type(v) is not int or v<0 or v>4 for v in grades.values()):raise ValueError('Each observed regional grade must be an integer from 0 to 4. Unknown grades are not allowed.')
 local={n:{'factor':f,'observed_grade':grades[n],'local_score':f*grades[n]} for n,f in FACTORS.items()};score=sum(r['local_score'] for r in local.values())
 category='No lesions' if score==0 else 'Mild' if score<=18 else 'Moderate' if score<=30 else 'Severe' if score<=38 else 'Very severe'
 return {'protocol':'GAGS worksheet: Kaya et al. 2022 implementation','score':score,'category':category,'regional_contributions':local,'input_basis':'Manually supplied regional observations','automated_from_image':False,'faculty_protocol_approved':False,'clinical_validation_of_this_app':False,'reference':SOURCE,'note':'Research calculation; requires expert verification. Not a model-derived diagnosis.'}
if __name__=='__main__':
 assert calculate_gags({n:0 for n in FACTORS})['score']==0
 assert calculate_gags({n:4 for n in FACTORS})['score']==44
 assert calculate_gags({'forehead':2,'right_cheek':2,'left_cheek':2,'nose':1,'chin':2,'chest_upper_back':2})['score']==21
 for missing in [{},dict(forehead=0)]:
  try:calculate_gags(missing);raise AssertionError('Missing observations accepted')
  except ValueError:pass
 import itertools
 boundaries={1:'Mild',18:'Mild',19:'Moderate',30:'Moderate',31:'Severe',38:'Severe',39:'Very severe',44:'Very severe'}
 seen=set()
 for values in itertools.product(range(5),repeat=6):
  grades=dict(zip(FACTORS,values));expected=sum(v*f for v,f in zip(values,FACTORS.values()))
  if expected in boundaries and expected not in seen:
   assert calculate_gags(grades)['category']==boundaries[expected];seen.add(expected)
 assert seen==set(boundaries)
 print('GAGS example, completeness and category-boundary checks passed')
