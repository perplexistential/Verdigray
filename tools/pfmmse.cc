// pfmmse REF.pfm A.pfm [x0 y0 x1 y1]: mean squared error (over RGB) and relative MSE, A vs REF; also means
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
static bool rd(const char* f, int& w, int& h, std::vector<float>& d){
	FILE* F=fopen(f,"rb"); if(!F) return false; char t[3]={0}; double s;
	if(fscanf(F,"%2s %d %d %lf",t,&w,&h,&s)!=4) return false; fgetc(F);
	int c = t[1]=='F'?3:1; d.resize((size_t)w*h*c); size_t n=fread(d.data(),4,d.size(),F); fclose(F); return n==d.size() && c==3; }
int main(int ac,char**av){ int w,h,w2,h2; std::vector<float> R,A;
	if(!rd(av[1],w,h,R)||!rd(av[2],w2,h2,A)||w!=w2||h!=h2){ fprintf(stderr,"bad input\n"); return 1; }
	double se=0, rse=0, mR=0, mA=0; long n=0;
	for(size_t i=0;i<R.size();i++){ double d=A[i]-R[i]; se+=d*d; rse+=d*d/(R[i]*R[i]+1e-2); mR+=R[i]; mA+=A[i]; n++; }
	printf("mse %.6g relmse %.6g meanRef %.6g meanA %.6g\n", se/n, rse/n, mR/n, mA/n); }
