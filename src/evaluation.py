"""Метрики в исходном масштабе и экспорт в Excel."""
import numpy as np,json
from .data_loader import ROOT

def metrics(y,p):
    y=np.asarray(y).ravel();p=np.asarray(p).ravel();e=y-p
    return {'MAE':float(np.mean(np.abs(e))),'MSE':float(np.mean(e**2)),'R':float(np.corrcoef(y,p)[0,1]) if np.std(p)>1e-12 else 0.0}

def export_xlsx(rows,details,corr,records):
    # Стандартный xlsxwriter для переносимого запуска в PyCharm.
    import xlsxwriter
    out=ROOT/'results/results_Comparison.xlsx'; wb=xlsxwriter.Workbook(str(out)); head=wb.add_format({'bold':True,'bg_color':'#D9E5F0','border':1,'text_wrap':True}); num=wb.add_format({'num_format':'0.0000'}); percent=wb.add_format({'num_format':'0.0%'});
    def write(name,headers,data,widths):
        s=wb.add_worksheet(name);s.freeze_panes(1,0);s.write_row(0,0,headers,head);s.set_row(0,30)
        for i,width in enumerate(widths):s.set_column(i,i,width)
        for i,row in enumerate(data,1):
            for j,v in enumerate(row):
                if v is not None:s.write(i,j,v,num if isinstance(v,float) else None)
        s.autofilter(0,0,len(data),len(headers)-1);return s
    raw=[r for r in rows if r['mode']=='raw'];sc=[r for r in rows if r['mode']=='scaled'];data=[]
    for r,s in zip(raw,sc):data.append([r['method'],r['horizon'],r['MAE'],r['MSE'],r['R'],s['MAE'],s['MSE'],s['R']])
    sheet=write('Сравнение',['Метод','Шагов','MAE raw','MSE raw','R raw','MAE scaled','MSE scaled','R scaled','Снижение MAE'],data,[29,9,15,19,12,15,19,12,16])
    for i in range(1,len(data)+1):sheet.write_formula(i,8,f'=1-F{i+1}/C{i+1}',percent,1-data[i-1][5]/data[i-1][2])
    write('Все запуски',['Метод','Шагов','Режим','MAE','MSE','R','Val MAE','Параметров','Настройки'],[[r['method'],r['horizon'],r['mode'],r['MAE'],r['MSE'],r['R'],r['val_MAE'],r['parameters'],json.dumps(r['settings'],ensure_ascii=False)] for r in details],[29,9,12,15,19,12,15,13,85]);
    write('Корреляции',['Признак','a','b','c','d','e','y(t+1)'],[[k,*map(float,row)] for k,row in zip(list('abcde')+['y(t+1)'],corr)],[15]*7)
    data=[]
    for r in records:
        if r['h']==7:
            ix=r['groups'][2]
            for j in range(7):
                m=metrics(r['actual'][ix,j],r['pred'][ix,j]);data.append([r['name'],r['mode'],j+1,m['MAE'],m['MSE'],m['R']])
    write('Горизонты',['Метод','Режим','Шаг','MAE','MSE','R'],data,[29,12,9,15,19,12]);wb.close()
