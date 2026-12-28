// WWW bond switching on a periodic four-coordinated network, Keating energy at fixed volume.
// rand_kT = 0: start from random points instead of the crystal; the attempts at rand_kT are then left out.
// ./switch nx ny nz seed x rand_kT anneal_kT0 anneal_kT1 sweeps out.txt
//   x<0: full randomisation (-x attempts per bond at rand_kT) and free anneal; 0<=x<1: target q = fraction of nodes without the ring environment of diamond
//   (every pair of bonds in exactly two 6-rings and no 5-ring), reached at rand_kT and then kept within 2 % of N during the anneal; 1<x<2: target x-1 of the {111} Bragg intensity (crystal 1), kept within 0.015. kT in eV for the a-Si Keating constants (alpha d^2 = 16.37 eV, beta/alpha 0.285).
//   anneal: sweeps attempts per bond, kT linear from kT0 to kT1. Lengths: d=1 inside, output in a.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <array>
#include <random>
#include <algorithm>
#include <ctime>
#include <string>
#include <sstream>
using namespace std;
typedef array<double,3> V;
const double AL=16.37,KB=3./16*AL,KA=3./8*.285*AL,D=sqrt(3.)/4;
int N; double L[3]; vector<V> X; vector<array<int,4>> nb,nb0; mt19937_64 rng; double U(){return uniform_real_distribution<double>(0,1)(rng);}
inline V dv(int i,int j){V r;for(int k=0;k<3;k++){double t=X[j][k]-X[i][k];t-=L[k]*nearbyint(t/L[k]);r[k]=t;}return r;}
vector<int> tagc,taga,tagb;int stampc=0,stampa=0,stampb=0; vector<int> idx; vector<V> F;
double centre(int i,bool f){ V r[4];double e=0;for(int a=0;a<4;a++)r[a]=dv(i,nb[i][a]);
  for(int a=0;a<4;a++){double s=r[a][0]*r[a][0]+r[a][1]*r[a][1]+r[a][2]*r[a][2]-1;e+=.5*KB*s*s;if(f)for(int k=0;k<3;k++){double g=.5*KB*4*s*r[a][k];F[nb[i][a]][k]-=g;F[i][k]+=g;}}
  for(int a=0;a<4;a++)for(int b=a+1;b<4;b++){double s=r[a][0]*r[b][0]+r[a][1]*r[b][1]+r[a][2]*r[b][2]+1./3;e+=KA*s*s;if(f)for(int k=0;k<3;k++){double g=2*KA*s;F[nb[i][a]][k]-=g*r[b][k];F[nb[i][b]][k]-=g*r[a][k];F[i][k]+=g*(r[a][k]+r[b][k]);}}
  return e;}
double energy(const vector<int>&C,bool f){ if(f)for(int i:C){F[i]={0,0,0};for(int j:nb[i])F[j]={0,0,0};} double e=0;for(int i:C)e+=centre(i,f);return e;}
// FIRE on the atoms A, energy terms C; returns the energy, or 1e30 when it will not get below Et
double relax(const vector<int>&A,const vector<int>&C,double Et,int itmax,double ftol){ static vector<V> v; v.assign(A.size(),V{0,0,0}); double dt=.08,al=.1;int np=0;double e=0;
  for(int it=0;it<itmax;it++){ e=energy(C,true);double P=0,ff=0,vv=0;for(size_t q=0;q<A.size();q++)for(int k=0;k<3;k++){double g=F[A[q]][k];P+=g*v[q][k];ff+=g*g;vv+=v[q][k]*v[q][k];}
    if(Et<1e29&&it>8&&e-.6*ff>Et)return 1e30; if(ff<ftol*ftol*A.size())break;
    if(P>0){double s=sqrt(vv/ff);for(size_t q=0;q<A.size();q++)for(int k=0;k<3;k++)v[q][k]=(1-al)*v[q][k]+al*s*F[A[q]][k];if(++np>5){dt=min(dt*1.1,.25);al*=.99;}}
    else{np=0;dt*=.5;al=.1;for(auto&w:v)w={0,0,0};}
    double mx=0;for(size_t q=0;q<A.size();q++)for(int k=0;k<3;k++){v[q][k]+=dt*F[A[q]][k];mx=max(mx,fabs(v[q][k])*dt);} double sc=mx>.12?.12/mx:1;for(size_t q=0;q<A.size();q++)for(int k=0;k<3;k++)X[A[q]][k]+=sc*dt*v[q][k]; }
  return energy(C,false);}
bool has(const array<int,4>&a,int j){return a[0]==j||a[1]==j||a[2]==j||a[3]==j;}
void rep(int i,int o,int n){for(int&j:nb[i])if(j==o){j=n;return;}}
// path i->j of length 2 or 3 without the bond ij: would close a ring of 3 or 4
bool small(int i,int j){for(int a:nb[i])if(a!=j){if(has(nb[a],j))return true;for(int b:nb[a])if(b!=i&&b!=j&&has(nb[b],j))return true;}return false;}
vector<char> bad; long nbad=0;
bool notdia(int i){int s[4][9],p[4][9];for(int a=0;a<4;a++){int u=nb[i][a],t=0;for(int k:nb[u])if(k!=i)for(int m:nb[k])if(m!=u){s[a][t]=m;p[a][t++]=k;}if(t!=9)return true;}
  for(int a=0;a<4;a++)for(int b=a+1;b<4;b++){int c=0;for(int x=0;x<9;x++)for(int y=0;y<9;y++){if(s[a][x]==s[b][y])c++;if(s[a][x]==p[b][y])return true;}if(c!=2)return true;}return false;}
// Bragg intensity of the four {111} of the crystal, 1 in the crystal; held in [blo,bhi] when hold is set
double rc[4],rs[4],B0=1,blo=0,bhi=2,bragg=1; bool hold=false; const int GG[4][3]={{1,1,1},{1,1,-1},{1,-1,1},{-1,1,1}};
void ph(const V&p,int g,double&c,double&s){double t=2*M_PI*D*(GG[g][0]*p[0]+GG[g][1]*p[1]+GG[g][2]*p[2]);c=cos(t);s=sin(t);}
double bint(const double*c,const double*s){double r=0;for(int g=0;g<4;g++)r+=c[g]*c[g]+s[g]*s[g];return r/B0;}
void bfull(){for(int g=0;g<4;g++){rc[g]=rs[g]=0;double c,s;for(int i=0;i<N;i++){ph(X[i],g,c,s);rc[g]+=c;rs[g]+=s;}}bragg=bint(rc,rs);}
int isnew(int i,int j){return !has(nb0[i],j);}
long nnew=0,natt=0,nacc=0; vector<int> all;
bool attempt(double kT,long lo,long hi,int shells){ natt++; int B=rng()%N,C=nb[B][rng()%4],A=nb[B][rng()%4],E=nb[C][rng()%4]; if(A==C||E==B||A==E||has(nb[A],C)||has(nb[B],E))return false;
  long dn=isnew(A,C)+isnew(B,E)-isnew(A,B)-isnew(C,E),now=nnew+dn;
  static vector<int> S,T; S.clear();stampa++;for(int i:{A,B,C,E}){if(taga[i]!=stampa){taga[i]=stampa;S.push_back(i);}} size_t b=0;for(int s=0;s<shells;s++){size_t e=S.size();for(;b<e;b++)for(int j:nb[S[b]])if(taga[j]!=stampa){taga[j]=stampa;S.push_back(j);}}
  T=S;stampc++;for(int i:S)tagc[i]=stampc;for(size_t q=0,e=S.size();q<e;q++)for(int j:nb[S[q]])if(tagc[j]!=stampc){tagc[j]=stampc;T.push_back(j);}
  double e0=energy(T,false); auto undo=[&]{rep(A,C,B);rep(B,E,A);rep(C,A,E);rep(E,B,C);};
  rep(A,B,C);rep(B,A,E);rep(C,E,A);rep(E,C,B); if(small(A,C)||small(B,E)){undo();return false;}
  static vector<int> R;static vector<char> ob;R.clear();long dq=0;stampb++;{for(int i:{A,B,C,E})if(tagb[i]!=stampb){tagb[i]=stampb;R.push_back(i);}size_t b0=0;for(int s=0;s<3;s++){size_t e=R.size();for(;b0<e;b0++){for(int j:nb[R[b0]])if(tagb[j]!=stampb){tagb[j]=stampb;R.push_back(j);}}}}
  ob.resize(R.size());for(size_t q=0;q<R.size();q++){ob[q]=bad[R[q]];bad[R[q]]=notdia(R[q]);dq+=bad[R[q]]-ob[q];} auto undoq=[&]{for(size_t q=0;q<R.size();q++)bad[R[q]]=ob[q];};
  if((nbad+dq>hi&&dq>0)||(nbad+dq<lo&&dq<0)){undoq();undo();return false;}
  static vector<V> sv;sv.resize(S.size());for(size_t q=0;q<S.size();q++)sv[q]=X[S[q]]; double Et=e0-kT*log(max(U(),1e-300));
  double e1=relax(S,T,Et,150,.02); if(e1>Et){for(size_t q=0;q<S.size();q++)X[S[q]]=sv[q];undoq();undo();return false;}
  if(hold){double c1[4],s1[4],c,s;for(int g=0;g<4;g++){c1[g]=rc[g];s1[g]=rs[g];for(size_t q=0;q<S.size();q++){ph(X[S[q]],g,c,s);c1[g]+=c;s1[g]+=s;ph(sv[q],g,c,s);c1[g]-=c;s1[g]-=s;}}
    double b1=bint(c1,s1);if((b1>bhi&&b1>bragg)||(b1<blo&&b1<bragg)){for(size_t q=0;q<S.size();q++)X[S[q]]=sv[q];undoq();undo();return false;} for(int g=0;g<4;g++){rc[g]=c1[g];rs[g]=s1[g];}bragg=b1;}
  nnew=now;nbad+=dq;nacc++;return true;}
double global(double ftol,int it){return relax(all,all,1e30,it,ftol);}
// checkpoint of a long run (x<0 only): the whole state every AL_CK s of processor time; a restart goes on from it and gives the same network
struct Ck{long ph,m,nnew,nbad,natt,nacc,last,a0;}; double ckt=0; 
void save(const string&f,Ck k){string t=f+".part";FILE*o=fopen(t.c_str(),"wb");k.nnew=nnew;k.nbad=nbad;k.natt=natt;k.nacc=nacc;fwrite(&k,sizeof k,1,o);fwrite(X.data(),sizeof(V),N,o);fwrite(nb.data(),sizeof(nb[0]),N,o);fwrite(bad.data(),1,N,o);ostringstream s;s<<rng;string r=s.str();long n=r.size();fwrite(&n,sizeof n,1,o);fwrite(r.data(),1,n,o);bool ok=!ferror(o);if(fclose(o)==0&&ok)rename(t.c_str(),f.c_str());}
bool loadck(const string&f,Ck&k){FILE*o=fopen(f.c_str(),"rb");if(!o)return false;size_t g=fread(&k,sizeof k,1,o);g+=fread(X.data(),sizeof(V),N,o);g+=fread(nb.data(),sizeof(nb[0]),N,o);g+=fread(bad.data(),1,N,o);long n;g+=fread(&n,sizeof n,1,o);string r(n,0);g+=fread(&r[0],1,n,o);fclose(o);if(g!=size_t(2+3L*N+n))exit(5);istringstream s(r);s>>rng;nnew=k.nnew;nbad=k.nbad;natt=k.natt;nacc=k.nacc;return true;}
// random points with a least distance, bonds between near pairs without rings of 3 or 4; points left with free bonds are joined by moving bonds
void randomnet(){ double dmin=.80; int ng[3];double cs[3];for(int k=0;k<3;k++){ng[k]=int(L[k]/1.0);cs[k]=L[k]/ng[k];} auto cell=[&](const V&p){int q[3];for(int k=0;k<3;k++)q[k]=min(ng[k]-1,int(p[k]/cs[k]));return (q[0]*ng[1]+q[1])*ng[2]+q[2];};
  vector<vector<int>> G(ng[0]*ng[1]*ng[2]); auto near=[&](const V&p,double r,vector<pair<double,int>>&o){o.clear();int w=int(ceil(r));int q[3];for(int k=0;k<3;k++)q[k]=min(ng[k]-1,int(p[k]/cs[k]));
    for(int a=-w;a<=w;a++)for(int b=-w;b<=w;b++)for(int c=-w;c<=w;c++){int z=(((q[0]+a+ng[0])%ng[0])*ng[1]+(q[1]+b+ng[1])%ng[1])*ng[2]+(q[2]+c+ng[2])%ng[2];for(int j:G[z]){double s=0;for(int k=0;k<3;k++){double t=X[j][k]-p[k];t-=L[k]*nearbyint(t/L[k]);s+=t*t;}if(s<r*r)o.push_back({sqrt(s),j});}}};
  vector<pair<double,int>> o; for(int i=0;i<N;i++){int t=0;for(;;){V p;for(int k=0;k<3;k++)p[k]=U()*L[k];near(p,dmin,o);if(o.empty()){X[i]=p;G[cell(p)].push_back(i);break;}if(++t>20000){printf("no room\n");exit(10);}}}
  vector<int> dg(N,0);for(auto&w:nb)w={-1,-1,-1,-1}; auto add=[&](int i,int j){nb[i][dg[i]++]=j;nb[j][dg[j]++]=i;}; auto del=[&](int i,int j){for(int s=0;s<2;s++){int k=0;while(nb[i][k]!=j)k++;nb[i][k]=nb[i][--dg[i]];nb[i][dg[i]]=-1;swap(i,j);}};
  auto sm=[&](int i,int j){if(i==j)return true;for(int a=0;a<dg[i];a++){int u=nb[i][a];if(u==j)return true;for(int b=0;b<dg[u];b++){int w=nb[u][b];if(w==i)continue;if(w==j)return true;for(int e=0;e<dg[w];e++)if(nb[w][e]==j&&w!=i)return true;}}return false;};
  vector<pair<double,pair<int,int>>> P;for(int i=0;i<N;i++){near(X[i],2.0,o);for(auto&q:o)if(q.second>i)P.push_back({q.first,{i,q.second}});}sort(P.begin(),P.end());for(auto&q:P){int i=q.second.first,j=q.second.second;if(dg[i]<4&&dg[j]<4&&!sm(i,j))add(i,j);}
  long mv=0;for(;;){vector<int> f;for(int i=0;i<N;i++)if(dg[i]<4)f.push_back(i);if(f.empty())break;if(++mv>400L*N){printf("bonds not closed\n");exit(11);}
    int i=f[rng()%f.size()],j=-1;double best=1e9;for(int q:f)if(q!=i&&!sm(i,q)){V r=dv(i,q);double s=sqrt(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);if(s<best){best=s;j=q;}}
    if(j>=0&&best<2.0){add(i,j);continue;}
    near(X[i],2.2,o);if(o.size()<2)continue;int u=o[rng()%o.size()].second;if(u==i||dg[u]<4||sm(i,u))continue;int v=nb[u][rng()%4];if(v==i)continue;
    if(j>=0&&U()<.7){V r=dv(v,j),z=dv(i,j);if(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]>z[0]*z[0]+z[1]*z[1]+z[2]*z[2])continue;}
    del(u,v);if(sm(i,u)){add(u,v);continue;}add(i,u); if(dg[i]<4&&!sm(i,v))add(i,v);}
  for(int i=0;i<N;i++)for(int a=0;a<4;a++)for(int b=0;b<a;b++)if(nb[i][a]==nb[i][b]||nb[i][a]==i)exit(12);
  printf("random start: E/N %.1f, bonds moved %ld\n",global(.01,20000)/N,mv);fflush(stdout);}
int main(int c,char**v){ int n[3]={atoi(v[1]),atoi(v[2]),atoi(v[3])};long seed=atol(v[4]);double x=atof(v[5]),kR=atof(v[6]),k0=atof(v[7]),k1=atof(v[8]),sw=atof(v[9]); rng.seed(seed);
  double a=1/D;N=8*n[0]*n[1]*n[2];for(int k=0;k<3;k++)L[k]=n[k]*a; X.resize(N);nb.resize(N);tagc.assign(N,0);taga.assign(N,0);tagb.assign(N,0);bad.assign(N,0);F.resize(N);all.resize(N);for(int i=0;i<N;i++)all[i]=i;
  int f[4][3]={{0,0,0},{0,2,2},{2,0,2},{2,2,0}},d[4][3]={{1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1}};
  auto id=[&](int p[3]){int q[3];for(int k=0;k<3;k++)q[k]=((p[k]%(4*n[k]))+4*n[k])%(4*n[k]);int o=q[0]&1;for(int k=0;k<3;k++)q[k]=((q[k]-o)+4*n[k])%(4*n[k]);int cc[3]={q[0]/4,q[1]/4,q[2]/4};int r[3]={q[0]%4,q[1]%4,q[2]%4};int s=r[0]==0&&r[1]==0&&r[2]==0?0:r[0]==0?1:r[1]==0?2:3;return 2*(4*((cc[0]*n[1]+cc[1])*n[2]+cc[2])+s)+o;};
  for(int i=0;i<n[0];i++)for(int j=0;j<n[1];j++)for(int k=0;k<n[2];k++)for(int s=0;s<4;s++){int p[3]={4*i+f[s][0],4*j+f[s][1],4*k+f[s][2]};int A=id(p);for(int q=0;q<3;q++)X[A][q]=p[q]*a/4;for(int t=0;t<4;t++){int r[3]={p[0]+d[t][0],p[1]+d[t][1],p[2]+d[t][2]};int B=id(r);if(B%2!=1)return 9;nb[A][t]=B;nb[B][t]=A;if(t==0)for(int q=0;q<3;q++)X[B][q]=r[q]*a/4;}}
  for(int i=0;i<N;i++)for(int j:nb[i])if(!has(nb[j],i))return 8; nb0=nb; long NB=2*N; for(int i=0;i<N;i++)if(notdia(i)){printf("classifier\n");return 6;} double e=energy(all,false); if(fabs(e)>1e-6){printf("crystal energy %g\n",e);return 7;}
  clock_t t0=clock(); long G=max(20L,(long)N/20),last=0; auto glob=[&]{if(nacc-last>=G){global(.01,200);last=nacc;if(hold)bfull();}};
  bfull();B0*=bragg;bragg=1; if(x>1){hold=true;blo=0;while(bragg>x-1&&natt<4000*NB){attempt(kR,0,N,3);glob();}}
  else if(x>0){long tg=lround(x*N);while(nbad<tg&&natt<4000*NB){attempt(kR,0,tg+N/50,3);glob();}}
  if(x>=0)return 4; string cf=string(v[10])+".ck";const double every=getenv("AL_CK")?atof(getenv("AL_CK")):900; Ck k{0,0,0,0,0,0,0,0}; bool re=loadck(cf,k); if(re){last=k.last;printf("restart phase %ld m %ld\n",k.ph,k.m);fflush(stdout);}
  auto tick=[&](long ph,long m,long a0){double t=(double)clock()/CLOCKS_PER_SEC;if(t-ckt>every){ckt=t;Ck q{ph,m,0,0,0,0,last,a0};save(cf,q);}};
  const bool rnd=kR==0; if(rnd&&!re){randomnet();nb0=nb;for(int i=0;i<N;i++)bad[i]=notdia(i);nbad=0;for(int i=0;i<N;i++)nbad+=bad[i];}
  if(rnd)x=-1; if(!rnd&&(!re||k.ph==0))for(long m=re?k.m:0;m<(long)(-x*NB);m++){if(m%512==0)tick(0,m,0);attempt(kR,0,N,3);glob();}
  if(!re||k.ph==0)e=global(.003,3000); bfull(); printf("randomised: Bragg %.3f q %.3f new bonds %.4f attempts/bond %.2f accepted/bond %.3f E/N %.4f eV  cpu %.0f s\n",bragg,nbad/(double)N,nnew/(double)NB,natt/(double)NB,nacc/(double)NB,e/N,(double)(clock()-t0)/CLOCKS_PER_SEC);fflush(stdout);
  if(x>1){blo=x-1-.015;bhi=x-1+.015;} if(x!=0&&sw>0){long w=max(8L,(long)N/50),tg=lround(x*N),M=(long)(sw*NB),a0=re&&k.ph==1?k.a0:nacc;for(long m=re&&k.ph==1?k.m:0;m<M;m++){if(m%512==0)tick(1,m,a0);double kT=k0+(k1-k0)*m/M;attempt(kT,x>0&&x<1?tg-w:0,x>0&&x<1?tg+w:N,3);glob();if((m+1)%max(1L,M/5)==0){e=global(.005,1000);bfull();printf("  kT %.3f Bragg %.3f q %.3f new %.4f E/N %.4f acc %ld cpu %.0f s\n",kT,bragg,nbad/(double)N,nnew/(double)NB,e/N,nacc-a0,(double)(clock()-t0)/CLOCKS_PER_SEC);fflush(stdout);}}}
  e=global(1e-4,20000); FILE*o=fopen(v[10],"w");fprintf(o,"%d %d %d %d %ld %g %g %g %g %g %.6f %.6f %ld %ld %.4f\n",N,n[0],n[1],n[2],seed,x,kR,k0,k1,sw,nnew/(double)NB,e/N,natt,nacc,nbad/(double)N);
  for(int i=0;i<N;i++){for(int k=0;k<3;k++){double t=X[i][k]*D;fprintf(o,"%.7f ",t);}fprintf(o,"%d %d %d %d\n",nb[i][0],nb[i][1],nb[i][2],nb[i][3]);}fclose(o);
  printf("done %s q %.3f E/N %.4f new %.4f cpu %.0f s\n",v[10],nbad/(double)N,e/N,nnew/(double)NB,(double)(clock()-t0)/CLOCKS_PER_SEC);}
