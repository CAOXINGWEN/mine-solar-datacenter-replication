#include <math.h>
#include <stdlib.h>
/* Vectorise independent PV designs while preserving chronological battery state. */
void curve(const double *load,const double *cf,const double *r,int n,int m,double hours,double rte,double *out){
 const double eff=sqrt(rte); double total=0.;
 for(int t=0;t<n;t++) total+=load[t];
 for(int start=0;start<m;start+=64){
  int count=(m-start>64)?64:m-start;
  double soc[64]={0}, old[64], imp[64], peak[64], exp[64],green[64],err[64];
  for(int cycle=0;cycle<10;cycle++){
   for(int j=0;j<count;j++){old[j]=soc[j]; imp[j]=peak[j]=exp[j]=green[j]=0.;}
   for(int t=0;t<n;t++){
    const double l=load[t],f=cf[t];
    #pragma omp simd
    for(int j=0;j<count;j++){
     double gen=f*r[start+j], direct=(gen<l)?gen:l, excess=gen-direct, deficit=l-direct;
     double croom=(hours-soc[j])/eff;
     double charge=fmin(excess,fmin(1.,fmax(croom,0.)));
     double charge_state=soc[j]+eff*charge;
     double discharge=fmin(deficit,fmin(1.,charge_state*eff));
     soc[j]=charge_state-discharge/eff;
     double g=fmax(0.,deficit-discharge);
     imp[j]+=g;peak[j]=fmax(peak[j],g);exp[j]+=excess-charge;green[j]+=direct+discharge;
    }
   }
   double mx=0.;for(int j=0;j<count;j++){err[j]=fabs(soc[j]-old[j]);mx=fmax(mx,err[j]);}
   if(cycle>=1 && mx<1e-7)break;
   /* The annual SOC map is a clipped translation. For an upward drift,
      starting at the upper endpoint reaches its fixed point in one pass. */
   if(cycle==1)for(int j=0;j<count;j++)if(soc[j]>old[j]+1e-7)soc[j]=hours;
  }
  for(int j=0;j<count;j++){double *p=out+(start+j)*5;p[0]=green[j]/total;p[1]=imp[j];p[2]=peak[j];p[3]=exp[j];p[4]=err[j];}
 }
}
