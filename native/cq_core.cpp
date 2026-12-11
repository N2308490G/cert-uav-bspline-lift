// CQ40k-v1: representation-neutral fixed-trajectory query. No optimizer or clock repair.
#include "frozen_base.cpp"
#include <cstdint>
using Clock=std::array<double,3>;
constexpr double CQ_TOL=1e-8;
constexpr int CQ_DEPTH=15;
struct CQPiece { double a,du;Curve p,d,dd;Clock w;std::vector<Clock> basis; };
struct CQCount {uint64_t pos=0,deriv=0,rate=0,box=0,hull=0,lower=0,event=0,bisect=0;};
static double clk(Clock w,double x){double a=1-x;return a*a*w[0]+2*a*x*w[1]+x*x*w[2];}
static double cprim(Clock w,double x){return x*(w[0]+x*((w[1]-w[0])+x*(w[0]-2*w[1]+w[2])/3));}
static std::pair<Clock,Clock> csplt(Clock w){double a=(w[0]+w[1])/2,b=(w[1]+w[2])/2,m=(a+b)/2;return {{w[0],a,m},{m,b,w[2]}};}
static std::pair<double,double> prod(double a,double b,double c,double d){return {std::min({a*c,a*d,b*c,b*d}),std::max({a*c,a*d,b*c,b*d})};}
struct CQ {
 Geometry env;std::vector<CQPiece> pieces;std::vector<double> accum;CQCount count;
 V global_d{};double T=0,tmax=500,clear=1e100,gviol=0,vmax=0;V amax{};
 double fly=0,comm=0,uncertain=0;double raw[5]{};
 std::vector<double> data,active,peak,angles,lower,upper,soft;int B=1;std::vector<double> nomC,actC,loC,hiC;
 int locate(double u)const{int i=std::upper_bound(pieces.begin(),pieces.end(),u,[](double x,const CQPiece&s){return x<s.a;})-pieces.begin()-1;return std::clamp(i,0,int(pieces.size()-1));}
 V pos(double u){auto&s=pieces[locate(u)];count.pos++;return at(s.p,std::clamp((u-s.a)/s.du,0.,1.));}
 void frame(double u,V&q,V&v,V&a,double&tau,double&dta){
  auto&s=pieces[locate(u)];double x=std::clamp((u-s.a)/s.du,0.,1.);
  q=at(s.p,x);auto d=at(s.d,x),dd=at(s.dd,x);tau=clk(s.w,x);dta=2*((1-x)*(s.w[1]-s.w[0])+x*(s.w[2]-s.w[1]))/s.du;
  for(int j=0;j<3;j++){d[j]/=s.du;dd[j]/=s.du*s.du;v[j]=d[j]/tau;a[j]=(dd[j]*tau-d[j]*dta)/(tau*tau*tau);}
  count.pos++;count.deriv+=2;
 }
 double when(double u)const{int i=locate(u);auto&s=pieces[i];return accum[i]+s.du*cprim(s.w,std::clamp((u-s.a)/s.du,0.,1.));}
 double from_time(double t)const{
  int i=std::upper_bound(accum.begin(),accum.end(),t)-accum.begin()-1;i=std::clamp(i,0,int(pieces.size()-1));
  auto&s=pieces[i];double goal=(t-accum[i])/s.du,lo=0,hi=1,x=std::clamp((t-accum[i])/(accum[i+1]-accum[i]),0.,1.);
  for(int it=0;it<48;it++){double err=cprim(s.w,x)-goal;if(std::abs(err)<=2e-15*std::max(1.,T))break;
   if(err>0)hi=x;else lo=x;double z=x-err/clk(s.w,x);x=(z>lo&&z<hi)?z:(lo+hi)*.5;}
  return s.a+s.du*x;
 }
 double rate(V q,int k,double* angle=nullptr){count.rate++;return env.rate(q,k,angle);}
 std::pair<double,double> box(V l,V h,int k){count.box++;return env.ratebox(l,h,k);}
 void scan(V q){env.scan(q);clear=env.clear;gviol=env.gviol;double z=ground(q[0],q[1],env.terrain);for(auto w:env.waves)z+=w[4]+w[3]*std::sin(w[0]*q[0]+w[1]*q[1]+w[2]);raw[0]+=std::max(0.,z+.5-q[2]);}
 static double power(V v){
  double h=std::hypot(v[0],v[1]),x=h*h/(2*4.03*4.03);
  return .5*.6*1.225*.05*.503*h*h*h+p0*(1+3*(h/120)*(h/120))+p1/std::sqrt(std::sqrt(1+x*x)+x)+11.46*std::abs(v[2]);
 }
 void observe(V q,int k,double &r){double a;r=rate(q,k,&a);peak[k]=std::max(peak[k],r);angles[k]=std::max(angles[k],a);}
 void discrete(){
  V previous{},pv{};double dt=T/99;
  for(int i=0;i<100;i++){
   V q=pos(from_time(T*i/99));scan(q);
   for(size_t k=0;k<data.size();k++){double r;observe(q,k,r);if(r>=env.thresholds[k]){data[k]+=r*dt;active[k]+=dt;}}
   if(i){V v=sub(q,previous);for(double&z:v)z/=dt;vmax=std::max(vmax,norm(v));raw[1]+=std::max(0.,norm(v)-30.);fly+=power(v)*dt;
    if(i>1){auto a=sub(v,pv);for(int j=0;j<3;j++){amax[j]=std::max(amax[j],std::abs(a[j])/dt);raw[2+j]+=std::max(0.,std::abs(a[j])/dt-2.);}}pv=v;}
   previous=q;
  }
  comm=5*std::accumulate(active.begin(),active.end(),0.);
 }
 void edges(int k,double a,double b,double ra,double rb,std::vector<double>&cuts,int depth){
  count.event++;double m=(a+b)*.5;V q=pos(m),lo=q,hi=q;
  for(int j=0;j<3;j++){double r=(b-a)*.5*global_d[j]+1e-10;lo[j]-=r;hi[j]+=r;}
  auto bound=box(lo,hi,k);double h=env.thresholds[k];
  if(bound.first>h+1e-13||bound.second<h-1e-13)return;
  double rm=rate(q,k);
  if(depth<12){edges(k,a,m,ra,rm,cuts,depth+1);edges(k,m,b,rm,rb,cuts,depth+1);return;}
  uncertain+=b-a;
  if((ra>=h)==(rb>=h))return;
  bool left=ra>=h;for(int j=0;j<48;j++){count.bisect++;double c=(a+b)*.5;if((rate(pos(c),k)>=h)==left)a=c;else b=c;}
  cuts.push_back((a+b)*.5);
 }
 void continuous(const double*gx,const double*gw){
  double corr=0;
  for(int i=0;i<4097;i++){V q,v,a;double tau,dt;frame(double(i)/4096,q,v,a,tau,dt);scan(q);vmax=std::max(vmax,norm(v));
   raw[1]+=std::max(0.,norm(v)-30.);for(int j=0;j<3;j++){amax[j]=std::max(amax[j],std::abs(a[j]));raw[2+j]+=std::max(0.,std::abs(a[j])-2.);}
   double term=(i==0||i==4096?.5:1.)/4096*tau*power(v)-corr,z=fly+term;corr=(z-fly)-term;fly=z;
  }
  std::vector<V> q(1601);for(int i=0;i<1601;i++)q[i]=pos(double(i)/1600);
  for(size_t k=0;k<data.size();k++){
   std::vector<double> cuts{0.};double prev;observe(q[0],k,prev);
   for(int i=1;i<1601;i++){double r;observe(q[i],k,r);edges(k,double(i-1)/1600,double(i)/1600,prev,r,cuts,0);prev=r;}
   for(auto&s:pieces)if(s.a>0)cuts.push_back(s.a);for(int j=1;j<64;j++)cuts.push_back(double(j)/64);
   cuts.push_back(1.);std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
   for(size_t j=1;j<cuts.size();j++){
    double m=(cuts[j-1]+cuts[j])/2,h=(cuts[j]-cuts[j-1])/2;if(rate(pos(m),k)<env.thresholds[k])continue;
    for(int g=0;g<24;g++){double u=m+h*gx[g];auto&s=pieces[locate(u)];double w=h*gw[g]*clk(s.w,(u-s.a)/s.du);
     double rr=rate(pos(u),k);data[k]+=w*rr;active[k]+=w;for(int b=0;b<B;b++){double bw=h*gw[g]*clk(s.basis[b],(u-s.a)/s.du);nomC[k*B+b]+=bw*rr;actC[k*B+b]+=bw;}}
   }
  }
  comm=5*std::accumulate(active.begin(),active.end(),0.);
 }
 bool enclosure(const Curve& c,Clock w,double du,int depth){
  count.hull++;V lo=c[0],hi=lo;
  for(auto q:c)for(int j=0;j<3;j++){lo[j]=std::min(lo[j],q[j]);hi[j]=std::max(hi[j],q[j]);}
  double gu=0;for(auto h:env.terrain){
   double x=h[4]>=0?sep(h[0],lo[0],hi[0]):std::max(std::abs(h[0]-lo[0]),std::abs(h[0]-hi[0]));
   double y=h[4]>=0?sep(h[1],lo[1],hi[1]):std::max(std::abs(h[1]-lo[1]),std::abs(h[1]-hi[1]));
   gu+=h[4]*std::exp(-.5*((x/h[2])*(x/h[2])+(y/h[3])*(y/h[3])));
  }
  for(auto z:env.waves){
   double xm=(lo[0]+hi[0])/2,ym=(lo[1]+hi[1])/2,rad=.5*(std::abs(z[0])*(hi[0]-lo[0])+std::abs(z[1])*(hi[1]-lo[1]));
   gu+=z[4]+std::min(std::abs(z[3]),z[3]*std::sin(z[0]*xm+z[1]*ym+z[2])+std::abs(z[3])*rad);
  }
  bool ok=lo[0]>=-CQ_TOL&&hi[0]<=800+CQ_TOL&&lo[1]>=-CQ_TOL&&hi[1]<=800+CQ_TOL&&hi[2]<=122+CQ_TOL&&lo[2]>=gu+.5-CQ_TOL;
  for(auto o:env.obstacles)ok &= std::hypot(sep(o[0],lo[0],hi[0]),sep(o[1],lo[1],hi[1]))>=o[2]-CQ_TOL;
  double wl=std::min({w[0],w[1],w[2]}),wh=std::max({w[0],w[1],w[2]});
  if(wl<=0)return false;
  auto d=derivative(c),dd=derivative(d);for(auto&v:d)for(auto&x:v)x/=du;for(auto&v:dd)for(auto&x:v)x/=du*du;
  double dl=2*(w[1]-w[0])/du,dh=2*(w[2]-w[1])/du;if(dl>dh)std::swap(dl,dh);
  for(auto v:d)ok &= norm(v)<=(30+CQ_TOL)*wl;
  for(int j=0;j<3;j++){
   double vl=d[0][j],vh=vl,al=dd[0][j],ah=al;
   for(auto v:d){vl=std::min(vl,v[j]);vh=std::max(vh,v[j]);}
   for(auto v:dd){al=std::min(al,v[j]);ah=std::max(ah,v[j]);}
   auto [ap,aq]=prod(al,ah,wl,wh);auto[vp,vq]=prod(vl,vh,dl,dh);
   ok &= std::max(std::abs(ap-vq),std::abs(aq-vp))<=(2+CQ_TOL)*wl*wl*wl;
  }
  if(ok)return true;if(depth>=CQ_DEPTH)return false;
  auto [l,r]=split(c);auto[wlft,wrgt]=csplt(w);
  return enclosure(l,wlft,du/2,depth+1)&&enclosure(r,wrgt,du/2,depth+1);
 }
 void databound(const Curve&c,Clock w,const std::vector<Clock>&basis,double du,int depth){
  count.lower++;
  if(depth>0){auto[l,r]=split(c);auto[wl,wr]=csplt(w);std::vector<Clock> bl(B),br(B);for(int b=0;b<B;b++){auto[x,y]=csplt(basis[b]);bl[b]=x;br[b]=y;}databound(l,wl,bl,du/2,depth-1);databound(r,wr,br,du/2,depth-1);return;}
  V lo=c[0],hi=lo;for(auto q:c)for(int j=0;j<3;j++){lo[j]=std::min(lo[j],q[j]-1e-10);hi[j]=std::max(hi[j],q[j]+1e-10);}
  double mass=du*(w[0]+w[1]+w[2])/3;
  for(size_t k=0;k<data.size();k++){auto[rl,rh]=box(lo,hi,k);
   if(rl>=env.thresholds[k]+1e-13){lower[k]+=mass*(rl-1e-13);for(int b=0;b<B;b++)loC[k*B+b]+=du*(basis[b][0]+basis[b][1]+basis[b][2])/3*(rl-1e-13);}
   if(rh>=env.thresholds[k]-1e-13){upper[k]+=mass*(rh+1e-13);for(int b=0;b<B;b++)hiC[k*B+b]+=du*(basis[b][0]+basis[b][1]+basis[b][2])/3*(rh+1e-13);}
  }
 }
 bool conservative(const double*demand,bool refine){
  for(int level:{11,13,16}){
   std::fill(lower.begin(),lower.end(),0.);std::fill(upper.begin(),upper.end(),0.);std::fill(loC.begin(),loC.end(),0.);std::fill(hiC.begin(),hiC.end(),0.);
   for(auto&s:pieces){int depth=std::max(0,int(std::ceil(level+std::log2(s.du))));databound(s.p,s.w,s.basis,s.du,depth);}
   bool pass=true;for(size_t k=0;k<data.size();k++)pass &= lower[k]>=demand[k];if(pass)return true;if(!refine)return false;
  }return false;
 }
 void diagnostics(double*out){
  int K=data.size(),cols=12+2*K;
  for(int i=0;i<193;i++){
   double u=double(i)/192;V q,v,a;double tau,dt;frame(u,q,v,a,tau,dt);double h=std::hypot(v[0],v[1]),xx=h*h/(2*4.03*4.03),qv=std::hypot(1.,xx);
   double grad=p0*(1-3*(h/120)*(h/120))-2*(.5*.6*1.225*.05*.503)*h*h*h+p1/std::sqrt(qv+xx)*(1+xx/qv);
   double*o=out+i*cols;
   o[0]=u;o[1]=when(u);o[2]=tau;o[3]=h;o[4]=norm(v);o[5]=v[2];o[6]=a[0];o[7]=a[1];o[8]=a[2];o[9]=power(v);o[10]=grad;o[11]=dt;
   for(int k=0;k<K;k++){double r=rate(q,k),sig=1/(1+std::exp(std::clamp(-(r-env.thresholds[k])/.15,-700.,700.)));
    o[12+k]=r;o[12+K+k]=r*sig;soft[k]+=(i==0||i==192?.5:1.)/192*r*sig*tau;if(r>=env.thresholds[k])o[10]+=5;}
  }
 }
};
extern "C" int cq_query(int ns,const int*degrees,const double*cuts,const double*cps,const double*tcs,
 int K,const double*nodes,const double*th,const double*demand,int np,const double*peaks,int nf,const double*nfz,
 int nw,const double*waves,const double*shifts,const double*gains,double tmax,int mode,const double*gx,const double*gw,
 int B,const double*wb,double*out,double*diag,double*cbout,uint64_t*counter){
 try{
  CQ c;c.tmax=tmax;c.B=B;auto&g=c.env;
  g.nodes.resize(K);g.thresholds.assign(th,th+K);g.shifts.assign(shifts,shifts+K);g.gains.assign(gains,gains+K);
  g.terrain.resize(np);g.obstacles.resize(nf);g.waves.resize(nw);
  for(int i=0;i<K;i++)std::copy_n(nodes+3*i,3,g.nodes[i].data());
  for(int i=0;i<np;i++)std::copy_n(peaks+5*i,5,g.terrain[i].data());
  for(int i=0;i<nf;i++)std::copy_n(nfz+3*i,3,g.obstacles[i].data());
  for(int i=0;i<nw;i++)std::copy_n(waves+5*i,5,g.waves[i].data());
  size_t offset=0;c.accum.push_back(0.);
  for(int i=0;i<ns;i++){
   CQPiece s;s.a=cuts[i];s.du=cuts[i+1]-cuts[i];s.p.resize(degrees[i]+1);std::copy_n(tcs+3*i,3,s.w.data());s.basis.resize(B);for(int b=0;b<B;b++)for(int j=0;j<3;j++)s.basis[b][j]=wb[(i*3+j)*B+b];
   for(int j=0;j<=degrees[i];j++)std::copy_n(cps+offset+3*j,3,s.p[j].data());offset+=3*(degrees[i]+1);
   s.d=derivative(s.p);s.dd=derivative(s.d);
   for(auto v:s.d)for(int j=0;j<3;j++)c.global_d[j]=std::max(c.global_d[j],std::abs(v[j])/s.du);
   c.accum.push_back(c.accum.back()+s.du*(s.w[0]+s.w[1]+s.w[2])/3);c.pieces.push_back(s);
  }
  c.T=c.accum.back();c.data.resize(K);c.active.resize(K);c.peak.resize(K);c.angles.assign(K,-90);c.lower.resize(K);c.upper.resize(K);c.soft.resize(K);c.nomC.resize(K*B);c.actC.resize(K*B);c.loC.resize(K*B);c.hiC.resize(K*B);
  g.gviol=std::max(norm(sub(c.pieces.front().p.front(),{0,0,100})),norm(sub(c.pieces.back().p.back(),{800,800,100})))/800.;
  if(mode)c.continuous(gx,gw);else c.discrete();
  double violation=c.gviol+std::max(0.,c.vmax/30-1)+std::max(0.,c.T/tmax-1);
  for(double a:c.amax)violation+=std::max(0.,a/2-1);
  for(int k=0;k<K;k++)violation+=std::max(0.,(demand[k]-c.data[k])/std::max(1.,demand[k]));
  if(violation<1e-13)violation=0;
  int status=violation?0:(mode?2:1);
  bool data_ok=false;if(mode)data_ok=c.conservative(demand,violation==0);
  if(mode&&!violation){
   bool ok=true;for(auto&s:c.pieces)if(!c.enclosure(s.p,s.w,s.du,0)){ok=false;break;}
   if(!ok)status=3;else status=data_ok?2:4;
  }
  c.diagnostics(diag);
  size_t idx=0;for(auto*v:{&c.nomC,&c.loC,&c.hiC,&c.actC})for(double x:*v)cbout[idx++]=x;
  // scalars then eight K-vectors.
  out[0]=c.T;out[1]=c.fly;out[2]=c.comm;out[3]=violation;out[4]=status;out[5]=c.vmax;
  for(int j=0;j<3;j++)out[6+j]=c.amax[j];
  out[9]=c.clear;out[10]=c.uncertain;out[11]=c.gviol;
  int j=12;for(auto*v:{&c.data,&c.active,&c.peak,&c.angles,&c.lower,&c.upper,&c.soft})for(double x:*v)out[j++]=x;
  for(int i=0;i<5;i++)out[12+7*K+i]=c.raw[i];
  const auto&z=c.count;uint64_t cc[]={z.pos,z.deriv,z.rate,z.box,z.hull,z.lower,z.event,z.bisect,193};
  std::copy_n(cc,9,counter);return 0;
 }catch(...){return 1;}
}
