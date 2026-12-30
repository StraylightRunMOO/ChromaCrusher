#include "ChromaCrusher.h"
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#x);return 1;}}while(0)
static uint32_t rng=UINT32_C(0x17923417);
static uint32_t next(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static cc_rgb8 color(void){uint32_t r=next();cc_rgb8 c={(uint8_t)r,(uint8_t)(r>>8),(uint8_t)(r>>16)};return c;}
static int test_color(void){
    static const cc_rgb8 rgb[]={{0,0,0},{255,255,255},{255,0,0},{0,255,0},{0,0,255}};
    static const cc_vec3 expected[]={{0,0,0},{1,0,0},{.627955f,.224863f,.125846f},{.866440f,-.233887f,.179498f},{.452014f,-.032457f,-.311528f}};
    for(size_t i=0;i<5;i++){
        cc_vec3 v;CHECK(cc_color_convert(rgb[i],CC_OKLAB,&v)==CC_OK);
        CHECK(fabsf(v.x-expected[i].x)<2e-5f&&fabsf(v.y-expected[i].y)<2e-5f&&fabsf(v.z-expected[i].z)<2e-5f);
    }
    for(int space=CC_RGB;space<=CC_OKLAB;space++)for(unsigned i=0;i<10000;i++){
        cc_rgb8 c=color();cc_vec3 v;CHECK(cc_color_convert(c,(cc_space)space,&v)==CC_OK);
        cc_rgb8 r=cc_inverse(v,(cc_space)space);
        CHECK(cc_rgb_equal(c,r));
    }
    return 0;
}
static int test_search(void){
    const size_t sizes[]={1,2,3,4,7,8,15,16,17,31,32,33,63,64,65,127,128,129,255,256};
    cc_rgb8 pal[256],input[273];uint8_t ref[273],out[273];
    for(unsigned space=CC_RGB;space<=CC_OKLAB;space++)for(size_t k=0;k<sizeof(sizes)/sizeof(*sizes);k++){
        size_t n=sizes[k];for(size_t i=0;i<n;i++)pal[i]=color();
        if(n>1)pal[n-1]=pal[0];
        for(size_t i=0;i<273;i++)input[i]=color();
        input[0]=pal[0];input[1]=pal[n-1];
        cc_options o=cc_default_options();o.space=(cc_space)space;o.backend=CC_SCALAR;
        o.weights[0]=2.0f;o.weights[1]=0.7f;
        cc_plan scalar;CHECK(cc_plan_init(&scalar,pal,n,&o)==CC_OK);
        CHECK(cc_quantize_batch(&scalar,input,273,ref,273)==CC_OK);
        CHECK(ref[0]==0&&ref[1]==0);
        /* Independent original-index brute force calculation. */
        for(size_t i=0;i<273;i++){
            cc_vec3 q;CHECK(cc_color_convert(input[i],o.space,&q)==CC_OK);
            q.x*=sqrtf(o.weights[0]);q.y*=sqrtf(o.weights[1]);q.z*=sqrtf(o.weights[2]);
            float best=INFINITY;size_t idx=0;
            for(size_t j=0;j<n;j++){
                cc_vec3 t;CHECK(cc_color_convert(pal[j],o.space,&t)==CC_OK);
                t.x*=sqrtf(o.weights[0]);t.y*=sqrtf(o.weights[1]);t.z*=sqrtf(o.weights[2]);
                float x=t.x-q.x,y=t.y-q.y,z=t.z-q.z,d=(x*x+y*y)+z*z;
                if(d<best){best=d;idx=j;}
            }
            CHECK(ref[i]==idx);
        }
        for(int b=CC_SCALAR;b<=CC_NEON;b++){
            if(!cc_backend_available((cc_backend)b))continue;
            cc_plan p;o.backend=(cc_backend)b;CHECK(cc_plan_init(&p,pal,n,&o)==CC_OK);
            CHECK(cc_quantize_batch(&p,input,273,out,273)==CC_OK);
            CHECK(memcmp(ref,out,273)==0);
            for(size_t i=0;i<273;i++){
                cc_match a,z;CHECK(cc_quantize(&scalar,input[i],&a)==CC_OK&&cc_quantize(&p,input[i],&z)==CC_OK);
                CHECK(a.index==z.index&&a.distance2==z.distance2);
            }
            cc_cache cache;CHECK(cc_cache_reset(&cache,&p)==CC_OK);
            CHECK(cc_quantize_cached(&cache,input,273,out,273)==CC_OK&&memcmp(ref,out,273)==0);
            CHECK(cc_quantize_cached(&cache,input,273,out,273)==CC_OK&&memcmp(ref,out,273)==0);
        }
    }
    cc_plan p;cc_options o=cc_default_options();
    CHECK(cc_plan_init(&p,pal,3,&o)==CC_OK);
    size_t n=p.count;CHECK(cc_plan_init(&p,pal,0,&o)==CC_EINVAL&&p.count==n);
    o.weights[0]=NAN;CHECK(cc_plan_init(&p,pal,3,&o)==CC_EINVAL&&p.count==n);
    memset(out,0xa5,sizeof(out));CHECK(cc_quantize_batch(&p,input,273,out,272)==CC_ECAP&&out[0]==0xa5);
    CHECK(cc_quantize_batch(&p,NULL,0,NULL,0)==CC_OK);
    CHECK(cc_quantize_batch(&p,input,SIZE_MAX,out,273)==CC_EINVAL);
    double mse=42;out[0]=255;CHECK(cc_mse(&p,input,out,1,&mse)==CC_EINVAL&&mse==42);
    return 0;
}
static int test_alpha_temporal(void){
    cc_rgba8 rgba[]={{255,0,0,0},{255,0,0,255},{255,0,0,64}};
    for(int b=CC_SCALAR;b<=CC_NEON;b++)if(cc_backend_available((cc_backend)b)){
        cc_options o=cc_default_options();o.backend=(cc_backend)b;
        cc_plan p;cc_match m;CHECK(cc_plan_init_rgba(&p,rgba,3,&o)==CC_OK);
        CHECK(cc_quantize_rgba(&p,rgba[2],&m)==CC_OK&&m.index==2&&m.distance2==0);
        cc_rgb8 r={255,0,0};CHECK(cc_quantize(&p,r,&m)==CC_OK&&m.index==1);
        cc_rgba8 bigger[33];for(size_t i=0;i<33;i++){bigger[i]=rgba[0];bigger[i].a=(uint8_t)(i*7u);}
        CHECK(cc_plan_init_rgba(&p,bigger,33,&o)==CC_OK);
        for(size_t i=0;i<33;i++)CHECK(cc_quantize_rgba(&p,bigger[i],&m)==CC_OK&&m.index==i);
    }
    cc_plan p;cc_rgb8 pal[2]={{0,0,0},{255,255,255}},in[4]={{127,127,127},{128,128,128},{255,255,255},{0,0,0}};
    cc_options o=cc_default_options();o.space=CC_RGB;
    CHECK(cc_plan_init(&p,pal,2,&o)==CC_OK);
    uint8_t prev[4]={1,0,0,255},out[4];size_t retained=0;
    CHECK(cc_quantize_temporal(&p,in,4,prev,.03f,out,4,&retained)==CC_OK);
    CHECK(out[0]==1&&out[1]==0&&out[2]==1&&out[3]==0&&retained==2);
    CHECK(cc_quantize_temporal(&p,in,4,prev,.03f,prev,4,&retained)==CC_OK&&memcmp(prev,out,4)==0);
    for(size_t i=0;i<4;i++){
        cc_match best;CHECK(cc_quantize(&p,in[i],&best)==CC_OK);
        cc_vec3 q;CHECK(cc_color_convert(in[i],CC_RGB,&q)==CC_OK);
        CHECK(cc_query_dist(&p,out[i],q,0)-best.distance2<=.03f+1e-6f);
    }
    return 0;
}
static int test_training(void){
    cc_palette_workspace *w=malloc(cc_palette_workspace_bytes());CHECK(w!=NULL);
    cc_rgb8 input[4096],med[256],km[256];float weights[4096];
    cc_palette_options opts=cc_default_palette_options();cc_palette_stats a,b;
    for(size_t i=0;i<4096;i++){input[i]=color();weights[i]=(float)(i%7u);}
    for(int space=CC_RGB;space<=CC_OKLAB;space++){
        opts.space=(cc_space)space;opts.algorithm=CC_MEDIAN_CUT;
        CHECK(cc_palette_build(w,input,4096,weights,32,&opts,med,256,&a)==CC_OK&&a.count==32);
        opts.algorithm=CC_KMEANS;opts.iterations=8;
        CHECK(cc_palette_build(w,input,4096,weights,32,&opts,km,256,&b)==CC_OK&&b.count==32);
        CHECK(b.distortion<=a.distortion+1e-9&&b.iterations<=8);
        cc_rgb8 again[256];cc_palette_stats c;
        CHECK(cc_palette_build(w,input,4096,weights,32,&opts,again,256,&c)==CC_OK&&memcmp(km,again,32*sizeof(*km))==0);
    }
    cc_rgb8 single={13,81,229};input[0]=single;input[1]=single;weights[0]=1;weights[1]=4;
    CHECK(cc_palette_build(w,input,2,weights,256,NULL,km,256,&b)==CC_OK&&b.count==1&&cc_rgb_equal(single,km[0]));
    opts.space=CC_RGB;opts.algorithm=CC_KMEANS;opts.iterations=10;
    input[0]=(cc_rgb8){0,0,0};input[1]=(cc_rgb8){255,255,255};weights[0]=3;weights[1]=1;
    CHECK(cc_palette_build(w,input,2,weights,1,&opts,km,1,&b)==CC_OK&&km[0].r==64);
    weights[1]=NAN;CHECK(cc_palette_build(w,input,2,weights,1,&opts,km,1,&b)==CC_EINVAL);
    weights[1]=0;weights[0]=0;CHECK(cc_palette_build(w,input,2,weights,1,&opts,km,1,&b)==CC_EINVAL);
    CHECK(cc_palette_build(w,input,2,NULL,256,&opts,km,255,&b)==CC_ECAP);
    free(w);return 0;
}
static int test_alignment(void){
    cc_align_workspace w;cc_rgb8 old[8],nextpal[8],out[8];uint8_t perm[8];
    for(size_t i=0;i<8;i++)old[i]=color();
    for(size_t i=0;i<8;i++)nextpal[i]=old[7-i];
    CHECK(cc_palette_align(&w,old,nextpal,8,CC_OKLAB,out,8,perm)==CC_OK);
    for(size_t i=0;i<8;i++)CHECK(cc_rgb_equal(out[i],old[i])&&perm[i]==7-i);
    /* Independent brute force 4! oracle. */
    for(unsigned t=0;t<100;t++){
        for(size_t i=0;i<4;i++){old[i]=color();nextpal[i]=color();}
        CHECK(cc_palette_align(&w,old,nextpal,4,CC_OKLAB,out,4,perm)==CC_OK);
        double got=0,best=INFINITY;
        for(size_t i=0;i<4;i++)got+=(double)cc_dist3(cc_transform_lut(old[i],CC_OKLAB,NULL),cc_transform_lut(out[i],CC_OKLAB,NULL));
        for(size_t a=0;a<4;a++)for(size_t b=0;b<4;b++)if(a!=b)for(size_t c=0;c<4;c++)if(c!=a&&c!=b){
            size_t ids[4]={a,b,c,6-a-b-c};double cost=0;
            for(size_t i=0;i<4;i++)cost+=(double)cc_dist3(cc_transform_lut(old[i],CC_OKLAB,NULL),cc_transform_lut(nextpal[ids[i]],CC_OKLAB,NULL));
            if(cost<best)best=cost;
        }
        CHECK(fabs(got-best)<1e-8);
    }
    return 0;
}
static int test_dither(void){
    cc_rgb8 pal[2]={{0,0,0},{255,255,255}},in[81];
    cc_plan p;cc_options o=cc_default_options();o.space=CC_RGB;
    CHECK(cc_plan_init(&p,pal,2,&o)==CC_OK);
    for(size_t width=1;width<=9;width++)for(size_t height=1;height<=9;height++){
        size_t n=width*height,sz=cc_dither_workspace_bytes(width);
        void *ws=malloc(sz);CHECK(ws!=NULL);uint8_t q[81],f[81];
        for(size_t i=0;i<n;i++)in[i]=pal[1];
        CHECK(cc_quantize_dither(&p,in,n,width,height,CC_DITHER_Q8,ws,sz,q,81)==CC_OK);
        for(size_t i=0;i<n;i++)CHECK(q[i]==1);
        for(size_t i=0;i<n;i++){in[i].r=(uint8_t)(128u+i%3u);in[i].g=in[i].r;in[i].b=in[i].r;}
        CHECK(cc_quantize_dither(&p,in,n,width,height,CC_DITHER_Q8,ws,sz,q,81)==CC_OK);
        CHECK(cc_quantize_dither(&p,in,n,width,height,CC_DITHER_FLOAT,ws,sz,f,81)==CC_OK);
        for(size_t i=0;i<n;i++)CHECK(q[i]<2&&f[i]<2);
        memset(q,0xa5,sizeof(q));
        CHECK(cc_quantize_dither(&p,in,n,width,height,CC_DITHER_Q8,ws,sz-1,q,81)==CC_ECAP&&q[0]==0xa5);
        free(ws);
    }
    CHECK(cc_dither_workspace_bytes(SIZE_MAX)==0);
    CHECK(cc_round_div(-21,42)==-1&&cc_round_div(21,42)==1);
    return 0;
}
static int test_parallel(void){
    enum{N=65537};cc_rgb8 *in=malloc(N*sizeof(*in));uint8_t *a=malloc(N),*b=malloc(N);
    CHECK(in&&a&&b);cc_rgb8 pal[17];for(size_t i=0;i<17;i++)pal[i]=color();
    for(size_t i=0;i<N;i++)in[i]=color();
    cc_plan p;CHECK(cc_plan_init(&p,pal,17,NULL)==CC_OK);
    for(size_t i=0;i<N;i++){cc_match m;CHECK(cc_quantize(&p,in[i],&m)==CC_OK);a[i]=m.index;}
    CHECK(cc_quantize_batch(&p,in,N,b,N)==CC_OK&&memcmp(a,b,N)==0);
    size_t retained;CHECK(cc_quantize_temporal(&p,in,N,b,0,b,N,&retained)==CC_OK&&memcmp(a,b,N)==0&&retained==N);
    free(in);free(a);free(b);return 0;
}
int main(void){
    if(test_color()||test_search()||test_alpha_temporal()||test_training()||test_alignment()||test_dither()||test_parallel())return 1;
    printf("PASS: reference transforms, exact backend/tails/ties, RGBA, bounded temporal, weighted training, optimal assignment, dithering, parallel (%s)\n",cc_backend_name(cc_detect_backend()));
    return 0;
}
