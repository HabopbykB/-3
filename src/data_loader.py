"""Чтение Excel и временное разбиение без пересечения целевых окон."""
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parents[1]
FEATURES=list('abcde')
SEED=42

def load_data():
    ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(ROOT/'data/Lab3_Dataset.xlsx') as z:
        root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        ss=ET.fromstring(z.read('xl/sharedStrings.xml'))
        strings=[''.join(t.text or '' for t in s.iter('{'+ns['m']+'}t')) for s in ss]
        rows=root.findall('.//m:row',ns)
        assert strings[int(rows[0].find("m:c[@r='G1']/m:v",ns).text)]=='Вариант 2'
        data=[]
        for row in rows[2:]:
            cells={c.get('r').rstrip('0123456789'):c.findtext('m:v',namespaces=ns) for c in row}
            data.append([float(cells[k]) for k in 'GHIJKL'])
    a=np.array(data); assert a.shape==(1000,6) and np.isfinite(a).all()
    return a

def prepare(a,h,scaled):
    x=a[:-h,:5]; y=np.column_stack([a[i:len(a)-h+i,5] for i in range(1,h+1)])
    # Границы по целевому времени; удаляем h-1 окон перед каждой границей.
    groups=[np.arange(0,700-h),np.arange(699,849-h),np.arange(848,len(x))]
    # 1 шаг: 699/149/151; 7 шагов: 693/143/145.
    if h==1: groups[1]=np.arange(699,848)
    sx=StandardScaler().fit(x[groups[0]]); sy=StandardScaler().fit(y[groups[0]])
    return (sx.transform(x) if scaled else x,sy.transform(y) if scaled else y,y,groups,sy,sx)
