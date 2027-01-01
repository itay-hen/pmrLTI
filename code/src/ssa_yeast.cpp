// ssa_yeast.cpp -- direct stochastic simulation of the yeast polarization model; prints P(max Gbg >= m).
// Usage: ssa_yeast t trajectories threads [reaction factor]...   (optional factors rescale rate constants, reaction 1..8)
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>
#include <cmath>
using namespace std;
int main(int argc,char**argv){ double T=atof(argv[1]); long N=atol(argv[2]); int nt=atoi(argv[3]); unsigned long seed=1; double kk[8]={0.0038,4e-4,0.042,0.010,0.011,0.100,1.05e3,3.21}; for(int i=4;i+1<argc;i+=2) kk[atoi(argv[i])-1]*=atof(argv[i+1]);
  vector<vector<long>> H(nt, vector<long>(64,0)); vector<thread> th;
  for(int w=0;w<nt;w++) th.emplace_back([&,w]{ mt19937_64 g(seed*7919+w); uniform_real_distribution<double> U(0,1);
    const int ch[8][7]={{1,0,0,0,0,0,0},{-1,0,0,0,0,0,0},{-1,0,1,0,0,0,0},{1,0,-1,0,0,0,0},{0,0,-1,-1,1,1,0},{0,0,0,0,-1,0,1},{0,0,0,1,0,-1,-1},{0,0,1,0,0,0,0}};
    for(long n=0;n<N/nt;n++){ int x[7]={50,2,0,50,0,0,0}; double t=0; int mx=0; double a[8];
      while(true){ a[0]=kk[0];a[1]=kk[1]*x[0];a[2]=kk[2]*x[1]*x[0];a[3]=kk[3]*x[2];a[4]=kk[4]*x[2]*x[3];a[5]=kk[5]*x[4];a[6]=kk[6]*x[6]*x[5];a[7]=kk[7];
        double a0=0; for(double v:a)a0+=v; t+=-log(1-U(g))/a0; if(t>T)break; double u=U(g)*a0; int r=0; while(r<7&&u>a[r]){u-=a[r];r++;}
        for(int k=0;k<7;k++)x[k]+=ch[r][k]; if(x[5]>mx)mx=x[5]; }
      H[w][mx]++; } });
  for(auto&z:th)z.join(); long tot=0; vector<long> h(64,0); for(auto&v:H)for(int i=0;i<64;i++){h[i]+=v[i];tot+=v[i];}
  long c=0; for(int m=63;m>=0;m--){ c+=h[m]; if(c>0) printf("P(M>=%d) = %.4g  (%ld)\n",m,(double)c/tot,c);} }
