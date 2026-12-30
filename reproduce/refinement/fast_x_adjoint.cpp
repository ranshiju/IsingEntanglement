// State vector for mask 2665. Site j (zero based) uses bit j.
// For entropy gradient use the real inner product 2 Re <adjoint | d psi>.
#include <complex>
#include <cmath>
using C = std::complex<double>;
constexpr int n=256;
inline void rotate(C* a, int bit, double phi){
    const double c=cos(phi/2);
    const C b(0,-sin(phi/2));
    for(int j=0;j<n;j+=2*bit) for(int k=j;k<j+bit;++k){
        C u=a[k],v=a[k+bit];
        a[k]=c*u+b*v; a[k+bit]=b*u+c*v;
    }
}
extern "C" void forward(int m,const double* x,const double* dt,const double* h,C* state){
    for(int j=0;j<n;++j) state[j]=1./16;
    for(int r=0;r<m;++r){
        if(r) for(int i=0;i<8;++i) rotate(state,1<<i,x[(r-1)*8+i]);
        for(int j=0;j<n;++j) state[j]*=std::polar(1.,-dt[r]*h[j]);
    }
}
extern "C" void backward(int m,const double* x,const double* dt,const double* h,
                         C* a,C* b,double* grad){
    for(int r=m-1;r>=0;--r){
        double d=0;
        for(int j=0;j<n;++j){
            d+=2*h[j]*imag(conj(b[j])*a[j]);
            C f=std::polar(1.,dt[r]*h[j]); a[j]*=f; b[j]*=f;
        }
        grad[(m-1)*8+r]=d;
        if(r) for(int i=7;i>=0;--i){
            double v=0;
            for(int j=0;j<n;++j) v+=imag(conj(b[j])*a[j^(1<<i)]);
            int k=(r-1)*8+i;
            grad[k]=v;
            rotate(a,1<<i,-x[k]); rotate(b,1<<i,-x[k]);
        }
    }
}
