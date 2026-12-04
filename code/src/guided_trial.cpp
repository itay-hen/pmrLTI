// stronger rival: trial-function guided simulation, rate u->v = kap*psi(v)/psi(u), psi a function of |x|_1, weight exp(int(sum rate - V)) psi(0)/psi(end)
#include <vector>
#include <cmath>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>
using namespace std;static double now(){return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();}
int main(int c,char**A){int d=atoi(A[1]);double kap=atof(A[2]),k0=atof(A[3]),cp=atof(A[4]),De=atof(A[5]),t=atof(A[6]),sec=atof(A[7]);int G=10,sd=c>8?atoi(A[8]):1;
 vector<double>lp(4000,0.);for(int k=1;k<4000;k++)lp[k]=lp[k-1]+log(min(1.,k*kap/((k0+2*cp)*k+(k&1?De:0))));
 vector<vector<double>>S(G);vector<thread>th;for(int w=0;w<G;w++)th.emplace_back([&,w]{mt19937_64 g(w+1000*sd);uniform_real_distribution<double>U(0,1);vector<int>x(d);double t0=now();
  while(now()-t0<sec){fill(x.begin(),x.end(),0);int K=0,z=d;double V=0,tm=0,lw=0;
   while(1){double up=kap*exp(lp[K+1]-lp[K]),dn=K?kap*exp(lp[K-1]-lp[K]):0;int nd=d-z,nu=2*d-nd;double tot=nu*up+nd*dn;
    double h=-log(1-U(g))/tot;if(tm+h>=t){lw+=(tot-V)*(t-tm);break;}tm+=h;lw+=(tot-V)*h;
    bool down=U(g)*tot<nd*dn;int i,e;do{i=U(g)*d;e=U(g)<.5?-1:1;}while((x[i]*e<0)!=down);
    int p=x[(i+1)%d],m=x[(i+d-1)%d],o=x[i],n=o+e;double q=k0*(n*n-o*o)+cp*((n-p)*(n-p)-(o-p)*(o-p)+(n-m)*(n-m)-(o-m)*(o-m))+((K&1)?-De:De);V+=q;if(!o)z--;if(!n)z++;x[i]=n;K+=down?-1:1;}
   S[w].push_back(lw-lp[K]);}});for(auto&q:th)q.join();
 double mx=-1e300;size_t n=0;for(auto&s:S)for(double z:s){mx=max(mx,z);n++;}double m=0,v=0;for(auto&s:S)for(double z:s){double e=exp(z-mx);m+=e;v+=e*e;}m/=n;v=v/n-m*m;
 printf("trial  ln x = %.5f +- %.5f (%zu paths, effective %.0f)\n",mx+log(m),sqrt(v/n)/m,n,m*m/(v+m*m)*n);}
