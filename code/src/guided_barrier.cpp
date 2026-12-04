// rival: continuous-time simulation with guided rates. hop u->v proposed at rate kap*B/(B+max(0,Vv-Vu)), sped up to exit rate >= Vu. reports ln x.
#include <vector>
#include <cmath>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
using namespace std;static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
int main(int c,char**A){int d=atoi(A[1]);double kap=atof(A[2]),k0=atof(A[3]),cp=atof(A[4]),De=atof(A[5]),t=atof(A[6]),sec=atof(A[7]);int G=10,sd=c>8?atoi(A[8]):1;double B=2*d*kap;
 vector<vector<double>>S(G);vector<thread>th;for(int w=0;w<G;w++)th.emplace_back([&,w]{mt19937_64 g(w+1000*sd);uniform_real_distribution<double>U(0,1);vector<int>x(d);vector<double>rr(2*d);double t0=now();
  while(now()-t0<sec){fill(x.begin(),x.end(),0);int par=0;double V=0,tm=0,lw=0;
   while(1){double tot=0;auto dv=[&](int i,int e){int p=x[(i+1)%d],m=x[(i+d-1)%d],o=x[i],n=o+e;return k0*(n*n-o*o)+cp*((n-p)*(n-p)-(o-p)*(o-p)+(n-m)*(n-m)-(o-m)*(o-m))+(par?-De:De);};
    for(int j=0;j<2*d;j++){double q=dv(j>>1,(j&1)?1:-1);tot+=rr[j]=kap*B/(B+max(0.,q));}
    double f=max(1.,V/tot);tot*=f;double h=-log(1-U(g))/tot;if(tm+h>=t){lw+=(tot-V)*(t-tm);break;}tm+=h;lw+=(tot-V)*h;
    double u=U(g)*tot/f;int j=0;while(j<2*d-1&&u>=rr[j]){u-=rr[j];j++;}lw+=log(kap/(rr[j]*f));int e=(j&1)?1:-1;V+=dv(j>>1,e);x[j>>1]+=e;par^=1;}
   S[w].push_back(lw);}});for(auto&q:th)q.join();
 double mx=-1e300;size_t n=0;for(auto&s:S)for(double z:s){mx=max(mx,z);n++;}double m=0,v=0;for(auto&s:S)for(double z:s){double e=exp(z-mx);m+=e;v+=e*e;}m/=n;v=v/n-m*m;
 printf("guided ln x = %.5f +- %.5f (%zu paths, effective %.0f)\n",mx+log(m),sqrt(v/n)/m,n,m*m/(v+m*m)*n);}
