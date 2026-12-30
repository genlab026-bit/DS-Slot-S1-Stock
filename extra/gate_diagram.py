"""Figure 1: the three gates as a decision procedure.   python -m extra.gate_diagram -> figures/figure_1_gates.png"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src import config as C

plt.rcParams.update({'font.family':'Times New Roman','font.size':10})
f,a=plt.subplots(figsize=(6.3,6.5));a.set_xlim(0,101);a.set_ylim(0,103);a.axis('off')
def box(x,y,w,h,head,body,fc='#f5f7fa',ec='#34495e'):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.2',fc=fc,ec=ec,lw=1))
    a.text(x+w/2,y+h-2.2,head,ha='center',va='top',weight='bold',fontsize=10)
    a.text(x+w/2,y+h-6.2,body,ha='center',va='top',fontsize=9,linespacing=1.25)
def arr(p,q,t=None,tx=0,ty=0):
    a.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color='#34495e',lw=1.1))
    if t:a.text((p[0]+q[0])/2+tx,(p[1]+q[1])/2+ty,t,fontsize=9,style='italic',ha='center',va='center')
box(2,86,62,16,'Inputs','Walk-forward forecasts and realised prices per stock\nand test day; benchmarks (random walk, ARIMA,\nalways-up, buy-and-hold); cost per round trip')
G=[('Gate 1: magnitude','Benchmark: no-drift random walk\nRule: Diebold-Mariano test favours the model\n(5 percent level, Holm over tickers)','No lower error than the\nlast price was detected'),
   ('Gate 2: direction','Benchmark: better of ARIMA and always-up\nRule: average hit rate at least 3.0 points higher and at\nleast one Holm-significant Pesaran-Timmermann test','No material directional\nadvantage was detected'),
   ('Gate 3: economic value','Benchmark: buy-and-hold, after costs\nRule: 95 percent bootstrap interval of the\nSharpe-ratio difference lies above zero','No gain over buying and\nholding was detected')]
ys=[64,42,20]
for (h,b,o),y in zip(G,ys):
    box(2,y,62,17,h,b); box(72,y,28,17,'Not passed',o,fc='white',ec='#8a949e')
    arr((64,y+8.5),(72,y+8.5),'no',0,1.8)
arr((33,86),(33,81));arr((33,64),(33,59),'yes',4);arr((33,42),(33,37),'yes',4);arr((33,20),(33,15),'yes',4)
box(2,1,62,14,'Output','Last gate passed, with effect sizes and intervals for all\ngates. A claim of trading value needs all three.')
f.savefig(C.paths()['figures'] / 'figure_1_gates.png',dpi=300,bbox_inches='tight',pad_inches=.05)
