import numpy as np, wave
SR=44100; rng=np.random.default_rng(7)
def save(name,x):
    x=np.clip(x,-1,1); w=wave.open(name,'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x*32767).astype(np.int16).tobytes()); w.close()
def fft_filter(x,lo,hi):
    X=np.fft.rfft(x); f=np.fft.rfftfreq(len(x),1/SR); X[(f<lo)|(f>hi)]=0; return np.fft.irfft(X,len(x))
def reverb(x,dur=2.2,mix=0.35):
    n=int(SR*dur); ir=rng.standard_normal(n)*np.exp(-np.linspace(0,7,n)); ir=fft_filter(ir,100,3000); ir/=np.abs(ir).sum()**0.5*40
    L=len(x)+n; y=np.fft.irfft(np.fft.rfft(x,L)*np.fft.rfft(ir,L),L)[:len(x)]
    return x*(1-mix)+y*mix*3
# tick (reloj) y ding
m=int(0.06*SR); tt=np.arange(m)/SR
tick=fft_filter(rng.standard_normal(m),1500,7000)*np.exp(-tt*90)+np.sin(2*np.pi*2200*tt)*np.exp(-tt*70)*0.6
save('tick.wav',tick/np.abs(tick).max()*0.9)
m=int(1.2*SR); tt=np.arange(m)/SR
ding=sum(a*np.sin(2*np.pi*f*tt)*np.exp(-tt*dcy) for f,a,dcy in [(1320,1,3.5),(2640,0.35,6),(3960,0.12,9),(1980,0.2,5)])
save('ding.wav',ding/np.abs(ding).max()*0.8)
# whoosh: ruido con filtro que barre de grave a agudo y regresa
m=int(0.55*SR); x=rng.standard_normal(m); out=np.zeros(m); seg=2048
for i in range(0,m,seg):
    c=np.sin(np.pi*i/m); lo=200+2500*c; out[i:i+seg]=fft_filter(x[i:i+seg],lo,lo*2.5)
out*=np.sin(np.pi*np.arange(m)/m)**2; save('whoosh.wav',out/np.abs(out).max()*0.8)
# pop
m=int(0.09*SR); tt=np.arange(m)/SR; f=np.linspace(900,250,m); p=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-tt*45)
save('pop.wav',p/np.abs(p).max()*0.85)
# golpe cinematográfico (boom grave + chasquido)
m=int(1.6*SR); tt=np.arange(m)/SR; f=np.linspace(85,38,m)
b=np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-tt*3.2)+fft_filter(rng.standard_normal(m),80,3000)*np.exp(-tt*40)*0.5
b=reverb(b,1.8,0.3); save('golpe.wav',b/np.abs(b).max()*0.9)
# sello (golpe seco de madera)
m=int(0.35*SR); tt=np.arange(m)/SR
s2=np.sin(2*np.pi*140*tt)*np.exp(-tt*28)+fft_filter(rng.standard_normal(m),400,4000)*np.exp(-tt*90)*0.7
save('sello.wav',s2/np.abs(s2).max()*0.9)
# tension: zumbido grave con batimiento y ruido que sube
m=int(8*SR); tt=np.arange(m)/SR
d=np.sin(2*np.pi*55*tt)+0.8*np.sin(2*np.pi*58.3*tt)+0.3*np.sin(2*np.pi*110.5*tt)
r=fft_filter(rng.standard_normal(m),300,2500)*(tt/8)**2*0.6
te=(d*0.5+r)*np.minimum(1,tt/1.5)*np.minimum(1,(8-tt)/1.0)
save('tension.wav',te/np.abs(te).max()*0.8)
print('ok')
