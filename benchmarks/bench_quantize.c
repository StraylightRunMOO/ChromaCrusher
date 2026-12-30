#define _POSIX_C_SOURCE 200809L
#include "ChromaCrusher.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
enum { N=262144, REPS=4 };
static uint32_t rng=123456789u;
static uint32_t rnd(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static double now(void){
    struct timespec ts;
    if(clock_gettime(CLOCK_MONOTONIC,&ts)!=0)abort();
    return (double)ts.tv_sec+(double)ts.tv_nsec*1e-9;
}
int main(void){
    cc_rgb8 pal[256],*in=malloc(N*sizeof(*in));
    uint8_t *ref=malloc(N),*out=malloc(N);
    if(!in||!ref||!out){free(in);free(ref);free(out);return 1;}
    for(size_t i=0;i<256u;i++)pal[i]=(cc_rgb8){(uint8_t)rnd(),(uint8_t)rnd(),(uint8_t)rnd()};
    for(size_t i=0;i<N;i++)in[i]=(cc_rgb8){(uint8_t)rnd(),(uint8_t)rnd(),(uint8_t)rnd()};
    printf("N=%d, reps=%d, million RGB queries/s (exact vs scalar)\n",N,REPS);
    for(int space=CC_YCBCR;space<=CC_OKLAB;space++){
        for(size_t k=16;k<=256;k*=4){
            cc_options o=cc_default_options();o.space=(cc_space)space;o.backend=CC_SCALAR;
            cc_plan plan;
            if(cc_plan_init(&plan,pal,k,&o)!=CC_OK||cc_quantize_batch(&plan,in,N,ref,N)!=CC_OK)return 2;
            for(int be=CC_SCALAR;be<=CC_NEON;be++){
                o.backend=(cc_backend)be;if(!cc_backend_available(o.backend))continue;
                if(cc_plan_init(&plan,pal,k,&o)!=CC_OK)return 2;
                double best=1e9;
                for(unsigned r=0;r<REPS;r++){
                    double t=now();if(cc_quantize_batch(&plan,in,N,out,N)!=CC_OK)return 2;
                    t=now()-t;if(t<best)best=t;
                    if(memcmp(ref,out,N)!=0){fprintf(stderr,"mismatch\n");return 3;}
                }
                printf("%-6s %3zu %-7s %8.2f\n",space==CC_OKLAB?"OKLab":"YCbCr",k,cc_backend_name(plan.backend),(double)N/best/1e6);
            }
        }
    }
    free(in);free(ref);free(out);return 0;
}
