// CPU-only civilian IoT simulation. Coordinates in m, time s, throughput Mbit/s.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

using V = std::array<double,3>;
using Curve = std::vector<V>;
using Peak = std::array<double,5>;
constexpr double pi=3.14159265358979323846;
const double snr=std::pow(10.,5.25), p0=.012/8*1.225*.05*.503*std::pow(120.,3),
 p1=1.1*std::pow(20.,1.5)/std::sqrt(2*1.225*.503);
double norm(V a){return std::sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2]);}
V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
Curve derivative(const Curve& p){
 Curve d(p.size()-1); for(size_t i=0;i<d.size();++i)for(int j=0;j<3;++j)d[i][j]=d.size()*(p[i+1][j]-p[i][j]);return d;
}
void weights(int m,double u,double *w){
 if(u==0 || u==1){std::fill(w,w+m,0.);w[u==0?0:m-1]=1.;return;}
 bool rev=u>.5; double s=rev?1-u:u, t=1-s, b=std::pow(t,m-1);
 for(int i=0;i<m;++i){w[rev?m-1-i:i]=b; b*=((m-1-i)*s)/((i+1)*t);}
}
V dot(const Curve&p,const double*w){
 V q{};for(size_t i=0;i<p.size();++i)for(int a=0;a<3;++a)q[a]+=w[i]*p[i][a];return q;
}
V at(const Curve&p,double u){std::array<double,45>w;weights(p.size(),u,w.data());return dot(p,w.data());}
const std::vector<double>& grid(int m,int n){
 static thread_local std::map<std::pair<int,int>,std::vector<double>> cache;
 auto &g=cache[{m,n}];if(g.empty()){g.resize(size_t(n)*m);for(int i=0;i<n;++i)weights(m,double(i)/(n-1),g.data()+size_t(i)*m);}return g;
}
double ground(double x,double y,const std::vector<Peak>& terrain){
 double z=0;for(auto h:terrain){double a=(x-h[0])/h[2], b=(y-h[1])/h[3];z+=h[4]*std::exp(-.5*(a*a+b*b));}return z;
}
double rate_from(double dist,double angle,double shift,double gain){double los=1/(1+10*std::exp(-.6*(angle-10)-shift));
 return std::log1p(snr*gain*(.2+.8*los)/std::pow(std::max(dist,1e-12),2.3))/std::log(2.);
}
double channel(V p,V node,double shift,double gain,double *angle=nullptr){auto v=sub(p,node);double d=norm(v);
 double a=180/pi*std::atan2(v[2],std::hypot(v[0],v[1]));if(angle)*angle=a;return rate_from(d,a,shift,gain);}
double sep(double v,double a,double b){return std::max({0.,a-v,v-b});}
std::pair<double,double> box_rate(V lo,V hi,V node,double shift,double gain){
 for(int j=0;j<3;++j){lo[j]-=node[j];hi[j]-=node[j];}
 double near[3],far[3];for(int j=0;j<3;++j){near[j]=sep(0.,lo[j],hi[j]);far[j]=std::max(std::abs(lo[j]),std::abs(hi[j]));}
 double hmin=std::hypot(near[0],near[1]), hmax=std::hypot(far[0],far[1]);
 double amin=std::atan2(lo[2],lo[2]>=0?hmax:hmin)*180/pi,amax=std::atan2(hi[2],hi[2]>=0?hmin:hmax)*180/pi;
 return {rate_from(std::hypot(hmax,far[2]),amin,shift,gain),rate_from(std::hypot(hmin,near[2]),amax,shift,gain)};
}
std::pair<Curve,Curve> split(const Curve& p){
 Curve work=p,l(p.size()),r(p.size());int n=p.size()-1;
 for(int j=0;j<=n;j++){l[j]=work[0];r[n-j]=work[n-j];for(int i=0;i<n-j;++i)for(int a=0;a<3;++a)work[i][a]=.5*(work[i][a]+work[i+1][a]);}
 return {l,r};
}
struct Geometry {
 Curve p,d,dd,nodes,obstacles;std::vector<Peak> terrain,waves; std::vector<double> shifts,gains;
 std::vector<double> thresholds,data,activity,peakrates,angles,uh,uz,weights_t;
 V amax{},global_d{}; double vmax=0,clear=1e100,gviol=0,comm=0,ev_uncert=0;
 bool dense=false;
 double rate(V q,size_t k,double *angle=nullptr) const {return channel(q,nodes[k],shifts[k],gains[k],angle);}
 std::pair<double,double> ratebox(V l,V h,size_t k) const{return box_rate(l,h,nodes[k],shifts[k],gains[k]);}
 void scan(V q){
  double z=ground(q[0],q[1],terrain);for(auto w:waves)z+=w[4]+w[3]*std::sin(w[0]*q[0]+w[1]*q[1]+w[2]);clear=std::min(clear,q[2]-z);
  gviol=std::max({gviol,-q[0]/800.,(q[0]-800)/800.,-q[1]/800.,(q[1]-800)/800.,(q[2]-122)/122.,(.5-clear)/122.});
  for(auto o:obstacles)gviol=std::max(gviol,(o[2]-std::hypot(q[0]-o[0],q[1]-o[1]))/std::max(1.,o[2]));
 }
 void record(V v,double w){uh.push_back(std::hypot(v[0],v[1]));uz.push_back(std::abs(v[2]));weights_t.push_back(w);vmax=std::max(vmax,norm(v));}
 void observe(V q,int k,double &r){double a;r=rate(q,k,&a);peakrates[k]=std::max(peakrates[k],r);angles[k]=std::max(angles[k],a);}
 double energy(double t,double &cf)const{
  double total=0, correction=0;for(size_t i=0;i<uh.size();++i){double v=uh[i]/t,x=v*v/(2*4.03*4.03);double power=.5*.6*1.225*.05*.503*v*v*v+p0*(1+3*(v/120.)*(v/120.))
    +p1/std::sqrt(std::sqrt(1+x*x)+x)+11.46*uz[i]/t;double term=weights_t[i]*power-correction;double updated=total+term;correction=(updated-total)-term;total=updated;}
  cf=t*comm;return total*t;
 }
 void discrete(){
  const auto &basis=grid(p.size(),100);V prev{},pv{};for(int i=0;i<100;++i){
   V q=dot(p,basis.data()+i*p.size());scan(q);
   for(size_t k=0;k<nodes.size();k++){double r;observe(q,k,r);if(r>=thresholds[k]){data[k]+=r/99.;activity[k]+=1.;}}
   if(i){V v=sub(q,prev);for(auto &b:v)b*=99.;record(v,1./99.);
    if(i>1){V a=sub(v,pv);for(int j=0;j<3;++j)amax[j]=std::max(amax[j],std::abs(a[j])*99.);}pv=v;}prev=q;
  }
  for(double& frac:activity)frac/=99.;
 }
 // Recurse on ambiguous cells of the 1601 grid. Unresolved intervals are reported.
 void edges(int k,double a,double b,double ra,double rb,std::vector<double>& cuts,int level){
  double m=(a+b)*.5; V q=at(p,m),lo=q,hi=q;
  for(int j=0;j<3;j++){double rad=.5*(b-a)*global_d[j]+1e-10;lo[j]-=rad;hi[j]+=rad;}
  auto bound=ratebox(lo,hi,k);double h=thresholds[k];
  if(bound.first>h+1e-13||bound.second<h-1e-13)return;
  double rm=rate(q,k);
  if(level<12){edges(k,a,m,ra,rm,cuts,level+1);edges(k,m,b,rm,rb,cuts,level+1);return;}
  ev_uncert+=b-a;
  if((ra>=h)==(rb>=h))return;
  bool left=ra>=h;for(int j=0;j<48;j++){double c=(a+b)*.5;if((rate(at(p,c),k)>=h)==left)a=c;else b=c;}
  cuts.push_back(.5*(a+b));
 }
 void continuous(const double *gx,const double *gw){
  int n=4097;const auto &b=grid(p.size(),n),&bd=grid(d.size(),n),&ba=grid(dd.size(),n);
  for(int i=0;i<n;++i){V q=dot(p,&b[i*p.size()]),v=dot(d,&bd[i*d.size()]),a=dot(dd,&ba[i*dd.size()]);scan(q);
    record(v, (i==0||i==n-1?.5:1.)/(n-1));for(int j=0;j<3;++j)amax[j]=std::max(amax[j],std::abs(a[j]));}
  n=1601;const auto &bb=grid(p.size(),n);std::vector<V> q(n);for(int i=0;i<n;i++)q[i]=dot(p,&bb[i*p.size()]);
  for(size_t k=0;k<nodes.size();k++){
   std::vector<double> cuts{0.}; double prev;observe(q[0],k,prev);
   for(int i=1;i<n;i++){double r;observe(q[i],k,r);edges(k,double(i-1)/(n-1),double(i)/(n-1),prev,r,cuts,0);prev=r;} cuts.push_back(1.);
   for(size_t j=1;j<cuts.size();j++){double m=.5*(cuts[j]+cuts[j-1]),h=.5*(cuts[j]-cuts[j-1]);
     if(rate(at(p,m),k)<thresholds[k])continue;
     activity[k]+=2*h;for(int g=0;g<24;g++)data[k]+=h*gw[g]*rate(at(p,m+h*gx[g]),k);}
  }
 }
 // Analytic convex hull bounds on position, terrain, NFZ, velocity, acceleration.
 bool hull(const Curve& c,double t,int level)const{
  V lo=c[0],hi=lo;for(auto q:c)for(int j=0;j<3;++j){lo[j]=std::min(lo[j],q[j]);hi[j]=std::max(hi[j],q[j]);}
  double gu=0;for(auto h:terrain){double x=h[4]>=0?sep(h[0],lo[0],hi[0]):std::max(std::abs(h[0]-lo[0]),std::abs(h[0]-hi[0]));
   double y=h[4]>=0?sep(h[1],lo[1],hi[1]):std::max(std::abs(h[1]-lo[1]),std::abs(h[1]-hi[1]));gu+=h[4]*std::exp(-.5*((x/h[2])*(x/h[2])+(y/h[3])*(y/h[3])));}
  for(auto w:waves){double xm=(lo[0]+hi[0])*.5,ym=(lo[1]+hi[1])*.5;
   double rad=.5*(std::abs(w[0])*(hi[0]-lo[0])+std::abs(w[1])*(hi[1]-lo[1]));
   gu+=w[4]+std::min(std::abs(w[3]),w[3]*std::sin(w[0]*xm+w[1]*ym+w[2])+std::abs(w[3])*rad);}
  constexpr double tol=1e-8;bool ok=lo[0]>=-tol&&hi[0]<=800+tol&&lo[1]>=-tol&&hi[1]<=800+tol&&hi[2]<=122+tol&&lo[2]>=gu+.5-tol;
  for(auto o:obstacles)ok &= std::hypot(sep(o[0],lo[0],hi[0]),sep(o[1],lo[1],hi[1]))>=o[2]-tol;
  Curve vel=derivative(c);for(auto v:vel)ok &= norm(v)<=30*t+tol*t;for(auto a:derivative(vel))for(double x:a)ok &= std::abs(x)<=2*t*t+tol*t*t;
  if(ok)return true;if(level>=15)return false;auto [l,r]=split(c); return hull(l,t*.5,level+1)&&hull(r,t*.5,level+1);
 }
 // Certified conservative data lower integral via Bernstein convex-hull boxes.
 void lower(const Curve& c,double width,int depth,std::vector<double>& out) const{
  if(depth>0){auto [l,r]=split(c);lower(l,width*.5,depth-1,out);lower(r,width*.5,depth-1,out);return;}
  V lo=c[0],hi=lo;for(auto q:c)for(int j=0;j<3;++j){lo[j]=std::min(lo[j],q[j]-1e-10);hi[j]=std::max(hi[j],q[j]+1e-10);}
  for(size_t k=0;k<nodes.size();k++){auto [r,s]=ratebox(lo,hi,k);if(r>=thresholds[k]+1e-13)out[k]+=width*(r-1e-13);}
 }
};
extern "C" {
void* uav_new(int m,const double* controls,int k,const double* node,const double* th,int np,const double* peaks,
 int nf,const double* nfz,int nw,const double* waves,const double* shifts,const double* gains,int dense,int endpoints,const double* gx,const double* gw){
 try{auto g=new Geometry();g->p.resize(m);g->nodes.resize(k);g->terrain.resize(np);g->obstacles.resize(nf);g->waves.resize(nw);g->shifts.assign(shifts,shifts+k);g->gains.assign(gains,gains+k);
  for(int i=0;i<nw;i++)std::copy_n(waves+5*i,5,g->waves[i].data());
  for(int i=0;i<m;i++)std::copy_n(controls+3*i,3,g->p[i].data());
  for(int i=0;i<k;i++)std::copy_n(node+3*i,3,g->nodes[i].data());
  for(int i=0;i<np;i++)std::copy_n(peaks+5*i,5,g->terrain[i].data());
  for(int i=0;i<nf;i++)std::copy_n(nfz+3*i,3,g->obstacles[i].data());
  g->d=derivative(g->p);g->dd=derivative(g->d);for(auto v:g->d)for(int j=0;j<3;j++)g->global_d[j]=std::max(g->global_d[j],std::abs(v[j]));
  g->thresholds.assign(th,th+k);g->data.resize(k);g->activity.resize(k);g->angles.assign(k,-90);g->peakrates.resize(k);g->dense=dense;
  if(dense)g->continuous(gx,gw);else g->discrete();g->comm=5*std::accumulate(g->activity.begin(),g->activity.end(),0.);
  if(endpoints)g->gviol=std::max({g->gviol,norm(sub(g->p.front(),{0,0,100}))/800,norm(sub(g->p.back(),{800,800,100}))/800});
  return g;}catch(...){return nullptr;}
}
void uav_free(Geometry *g){delete g;}
void uav_stats(Geometry*g,double* out){int j=0;for(double x:{g->vmax,g->amax[0],g->amax[1],g->amax[2],g->clear,g->gviol,g->ev_uncert})out[j++]=x;
 for(auto a:{&g->data,&g->activity,&g->peakrates,&g->angles})for(double x:*a)out[j++]=x;}
double uav_energy(Geometry*g,double t,double *c){return g->energy(t,*c);}
int uav_hull(Geometry*g,double t){return g->hull(g->p,t,0);}
int uav_lower(Geometry*g,double t,const double *demand,double *out){
 for(int depth:{7,10,13,16}){std::fill_n(out,g->nodes.size(),0.);std::vector<double> a(g->nodes.size());g->lower(g->p,1.,depth,a);
  bool ok=true;for(size_t k=0;k<a.size();++k){out[k]=a[k]*t;ok &= out[k]>=demand[k];}if(ok)return 1;}return 0;
}
// Bounded Brent (parabolic step with a golden-section fallback), endpoints included.
int uav_brent(Geometry*g,double lo,double hi,int cap,double *time){
 int n=0;auto f=[&](double t){++n;double c;return g->energy(t,c)+c;};double x=lo,w=lo,v=lo,fx=f(x),fw=fx,fv=fx;
 double best=x,bestf=fx;if(hi==lo||cap<=1){*time=x;return n;}
 double fhi=f(hi);if(fhi<bestf){best=hi;bestf=fhi;}double a=lo,b=hi,e=0,d=0;
 if(cap>2){x=w=v=a+.3819660112501051*(b-a);fx=fw=fv=f(x);if(fx<bestf){best=x;bestf=fx;}}
 while(n<cap){double mid=(a+b)*.5,tol=1.e-12*std::abs(x)+1.e-11;
  if(std::abs(x-mid)<=2*tol-(b-a)*.5)break;
  bool parab=false;if(std::abs(e)>tol){double rr=(x-w)*(fx-fv),q=(x-v)*(fx-fw),p=(x-v)*q-(x-w)*rr;
   q=2*(q-rr);if(q>0)p=-p;q=std::abs(q);double prior=e;e=d;
   if(q>0&&std::abs(p)<std::abs(.5*q*prior)&&p>q*(a-x)&&p<q*(b-x)){d=p/q;parab=true;double u=x+d;if(u-a<2*tol||b-u<2*tol)d=std::copysign(tol,mid-x);}}
  if(!parab){e=x>=mid?a-x:b-x;d=.3819660112501051*e;}
  double u=x+std::copysign(std::max(std::abs(d),tol),d),fu=f(u);if(fu<bestf){best=u;bestf=fu;}
  if(fu<=fx){if(u>=x)a=x;else b=x;v=w;fv=fw;w=x;fw=fx;x=u;fx=fu;}
  else{if(u<x)a=u;else b=u;if(fu<=fw||w==x){v=w;fv=fw;w=u;fw=fu;}else if(fu<=fv||v==x||v==w){v=u;fv=fu;}}
 }*time=best;return n;
}
}
