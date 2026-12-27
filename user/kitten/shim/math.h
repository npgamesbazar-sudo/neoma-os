#ifndef FS_MATH_H
#define FS_MATH_H
static __attribute__((unused)) float fabsf(float x){ return x<0?-x:x; }
static __attribute__((unused)) float sqrtf(float x){
  float y; __asm__ volatile("sqrtss %1,%0":"=x"(y):"x"(x)); return y;
}
static __attribute__((unused)) float expf(float x){
  if(x>80) return 5.5406224e34f;
  if(x<-80) return 0;
  int k=(int)(x*1.4426950408889634f+(x>=0?0.5f:-0.5f));
  float r=x-k*0.6931471805599453f;
  float p=1+r*(1+r*(0.5f+r*(0.16666667f+r*(0.041666668f+r*(0.008333334f+r*0.0013888889f)))));
  union{unsigned u;float f;}v; v.u=(unsigned)(k+127)<<23;
  return p*v.f;
}
static __attribute__((unused)) float sinf(float x){
  float k=x*0.15915494309189535f;
  int n=(int)(k+(k>=0?0.5f:-0.5f));
  float r=x-n*6.283185307179586f;
  float r2=r*r;
  return r*(1+r2*(-0.16666667f+r2*(0.008333334f+r2*(-0.0001984127f+r2*(2.7557319e-6f+r2*(-2.5052108e-8f+r2*1.6059044e-10f))))));
}
static __attribute__((unused)) float cosf(float x){ return sinf(x+1.5707963267948966f); }
static __attribute__((unused)) float tanhf(float x){
  if(x>10) return 1;
  if(x<-10) return -1;
  float e=expf(2*x); return (e-1)/(e+1);
}
static __attribute__((unused)) float atan2f(float y,float x){
  /* range-reduced atan via polynomial; accuracy ~1e-4, verify vs libm */
  if(x==0) return y>0?1.5707963f:(y<0?-1.5707963f:0);
  float z=y/x, a;
  int flip=0;
  if(z>1||z<-1){ z=1/z; flip=1; }
  float base=0;
  if(z>0.41421356f){ z=(z-1)/(z+1); base=0.78539816f; }
  else if(z<-0.41421356f){ z=(z+1)/(1-z); base=-0.78539816f; }
  float z2=z*z;
  a=z*(1+z2*(-0.33333333f+z2*(0.2f+z2*(-0.14285714f+z2*(0.11111111f+z2*(-0.09090909f+z2*(0.07692308f+z2*(-0.06666667f+z2*0.05882353f))))))));
  a+=base;
  if(flip) a=(a>=0?1.5707963f:-1.5707963f)-a;
  if(x<0) a+= (y>=0?3.14159265f:-3.14159265f);
  return a;
}
static __attribute__((unused)) long lrintf(float x){
  return (long)(x+(x>=0?0.5f:-0.5f));
}
#endif
/* appended logf via range reduction */
static __attribute__((unused)) float kitten_logf(float x){
  if(x<=0) return -80;
  union{float f;unsigned u;}v; v.f=x;
  int e=(int)((v.u>>23)&0xff)-127;
  v.u=(v.u&0x7fffff)|0x3f800000;
  float m=v.f; /* [1,2) */
  float z=(m-1)/(m+1), z2=z*z;
  float s=z*(1+z2*(0.33333333f+z2*(0.2f+z2*(0.14285714f+z2*0.11111111f))));
  return e*0.6931471805599453f+2*s;
}
#define logf kitten_logf
