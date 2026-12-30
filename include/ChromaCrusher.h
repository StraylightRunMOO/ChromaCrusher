/* ChromaCrusher 5.0 — MIT. Strict C11 / C++17 single-header quantizer.
 * Public plans are immutable after successful initialization. No hidden
 * allocations, locks or mutable global state. See README for contracts. */
#ifndef CHROMA_CRUSHER_H
#define CHROMA_CRUSHER_H
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>

#ifdef CC_USE_CHROMA
#include "chroma.h"
#endif
#if !defined(CC_NO_SIMD) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CC_X86_SIMD 1
#else
#define CC_X86_SIMD 0
#endif
#if !defined(CC_NO_SIMD) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define CC_ARM_SIMD 1
#else
#define CC_ARM_SIMD 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CC_VERSION_MAJOR 5
#define CC_VERSION_MINOR 0
#define CC_VERSION_PATCH 0
#define CC_MAX_COLORS 256u
#define CC_HIST_BITS 5u
#define CC_HIST_BINS (1u << (3u * CC_HIST_BITS))
#define CC_CACHE_SIZE 4096u

typedef enum { CC_OK=0, CC_EINVAL, CC_ECAP, CC_EUNSUPPORTED, CC_ENUMERIC } cc_status;
typedef enum { CC_RGB=0, CC_LINEAR_RGB, CC_YCBCR, CC_OKLAB } cc_space;
typedef enum { CC_AUTO=0, CC_SCALAR, CC_SSE2, CC_AVX2, CC_AVX512, CC_NEON } cc_backend;
typedef struct { uint8_t r,g,b; } cc_rgb8;
typedef struct { uint8_t r,g,b,a; } cc_rgba8;
typedef struct { float x,y,z; } cc_vec3;
typedef struct {
    cc_space space;
    cc_backend backend;
    float weights[3]; /* squared-distance weights, finite in [0,1e6], at least one >0 */
    float alpha_weight; /* straight alpha distance for RGBA plans */
} cc_options;
typedef struct {
    uint8_t index;
    float distance2;
} cc_match;
typedef struct {
    size_t count;
    cc_space space;
    cc_backend backend;
    float scale[3], alpha_scale;
    unsigned rgba;
    cc_rgb8 colors[CC_MAX_COLORS];
    uint8_t alpha[CC_MAX_COLORS];
    float x[CC_MAX_COLORS],y[CC_MAX_COLORS],z[CC_MAX_COLORS],a[CC_MAX_COLORS];
    float linear[256];
} cc_plan;

/* Defaults: perceptual Oklab, automatic exact backend, unit channel weights.
 * All coordinates normalized to approximately unit scale. */
static inline cc_options cc_default_options(void) {
    cc_options o={CC_OKLAB,CC_AUTO,{1.0f,1.0f,1.0f},0.1f}; return o;
}
static inline int cc_space_valid(cc_space s){return s>=CC_RGB && s<=CC_OKLAB;}
static inline float cc_clamp01(float x){return x<0.0f?0.0f:(x>1.0f?1.0f:x);}
static inline float cc_decode(float x) {
#ifdef CC_USE_CHROMA
    const srgb_t c={x,x,x};
    return chroma_srgb_to_rgb(&c).r;
#else
    return x<=0.04045f?x/12.92f:powf((x+0.055f)/1.055f,2.4f);
#endif
}
static inline float cc_encode(float x) {
    x=cc_clamp01(x);
#ifdef CC_USE_CHROMA
    const rgb_t c={x,x,x};
    return chroma_rgb_to_srgb(&c).r;
#else
    return x<=0.0031308f?12.92f*x:1.055f*powf(x,1.0f/2.4f)-0.055f;
#endif
}
static inline uint8_t cc_byte(float x) { return (uint8_t)(cc_clamp01(x)*255.0f+0.5f); }
static inline int cc_rgb_equal(cc_rgb8 a,cc_rgb8 b){return a.r==b.r&&a.g==b.g&&a.b==b.b;}

/* Reference Oklab transform: linear sRGB -> LMS, signed cube roots, Oklab.
 * Matrices from Bjorn Ottosson's updated direct linear-sRGB transform.
 * See https://bottosson.github.io/posts/oklab/ . */
static inline cc_vec3 cc_linear_to_oklab(float r,float g,float b) {
    float l=cbrtf(0.4122214708f*r+0.5363325363f*g+0.0514459929f*b);
    float m=cbrtf(0.2119034982f*r+0.6806995451f*g+0.1073969566f*b);
    float s=cbrtf(0.0883024619f*r+0.2817188376f*g+0.6299787005f*b);
    cc_vec3 v={0.2104542553f*l+0.7936177850f*m-0.0040720468f*s,
              1.9779984951f*l-2.4285922050f*m+0.4505937099f*s,
              0.0259040371f*l+0.7827717662f*m-0.8086757660f*s};return v;
}
static inline cc_vec3 cc_transform_lut(cc_rgb8 v,cc_space s,const float *linear) {
    float r=(float)v.r/255.0f,g=(float)v.g/255.0f,b=(float)v.b/255.0f;
    if(s==CC_YCBCR){
        cc_vec3 q={0.299f*r+0.587f*g+0.114f*b,
                   -0.168736f*r-0.331264f*g+0.5f*b,
                   0.5f*r-0.418688f*g-0.081312f*b};return q;
    }
    if(s==CC_LINEAR_RGB||s==CC_OKLAB){
        r=linear?linear[v.r]:cc_decode(r);
        g=linear?linear[v.g]:cc_decode(g);
        b=linear?linear[v.b]:cc_decode(b);
        if(s==CC_OKLAB)return cc_linear_to_oklab(r,g,b);
    }
    {cc_vec3 q={r,g,b};return q;}
}
/* Convert one sRGB8 color to an unweighted space. Invalid space -> EINVAL.
 * Out must not alias input object. Thread-safe, no allocation. */
static inline cc_status cc_color_convert(cc_rgb8 rgb,cc_space s,cc_vec3 *out){
    if(!out||!cc_space_valid(s))return CC_EINVAL;
    *out=cc_transform_lut(rgb,s,NULL);return CC_OK;
}
/* Convert an in-gamut or out-of-gamut finite coordinate to sRGB8, clipping
 * in encoded RGB. Used for palette centroid projection, not gamut mapping. */
static inline cc_rgb8 cc_inverse(cc_vec3 c,cc_space s){
    float r=c.x,g=c.y,b=c.z;
    if(s==CC_OKLAB){
        float l=c.x+0.3963377774f*c.y+0.2158037573f*c.z;
        float m=c.x-0.1055613458f*c.y-0.0638541728f*c.z;
        float n=c.x-0.0894841775f*c.y-1.2914855480f*c.z;
        l=l*l*l;m=m*m*m;n=n*n*n;
        r= 4.0767416621f*l-3.3077115913f*m+0.2309699292f*n;
        g=-1.2684380046f*l+2.6097574011f*m-0.3413193965f*n;
        b=-0.0041960863f*l-0.7034186147f*m+1.7076147010f*n;
    }else if(s==CC_YCBCR){
        r=c.x+1.402f*c.z;g=c.x-0.344136f*c.y-0.714136f*c.z;b=c.x+1.772f*c.y;
    }
    if(s==CC_OKLAB||s==CC_LINEAR_RGB){r=cc_encode(r);g=cc_encode(g);b=cc_encode(b);}
    {cc_rgb8 out={cc_byte(r),cc_byte(g),cc_byte(b)};return out;}
}
static inline float cc_dist3(cc_vec3 x,cc_vec3 y){
    float a=x.x-y.x,b=x.y-y.y,c=x.z-y.z;return (a*a+b*b)+c*c;
}
/* Available backend includes OS AVX state check via compiler CPU builtin.
 * Scalar always supported. Non-GNU x86 compilers use scalar fallback. */
static inline int cc_backend_available(cc_backend b){
    if(b==CC_SCALAR||b==CC_AUTO)return 1;
#if CC_X86_SIMD
    if(b==CC_SSE2)return __builtin_cpu_supports("sse2")!=0;
    if(b==CC_AVX2)return __builtin_cpu_supports("avx2")!=0;
    if(b==CC_AVX512)return __builtin_cpu_supports("avx512f")!=0;
#endif
#if CC_ARM_SIMD
    if(b==CC_NEON)return 1;
#endif
    return 0;
}
static inline cc_backend cc_detect_backend(void){
    /* AVX-512 highest width; explicit AVX2 override for downclock experiments. */
    if(cc_backend_available(CC_AVX512))return CC_AVX512;
    if(cc_backend_available(CC_AVX2))return CC_AVX2;
    if(cc_backend_available(CC_SSE2))return CC_SSE2;
    if(cc_backend_available(CC_NEON))return CC_NEON;
    return CC_SCALAR;
}
static inline const char *cc_backend_name(cc_backend b){
    switch(b){case CC_AUTO:return "auto";case CC_SCALAR:return "scalar";case CC_SSE2:return "sse2";case CC_AVX2:return "avx2";case CC_AVX512:return "avx512";case CC_NEON:return "neon";default:return "unknown";}
}
static inline int cc_options_valid(const cc_options *o){
    if(!o||!cc_space_valid(o->space)||o->backend<CC_AUTO||o->backend>CC_NEON)return 0;
    float sum=0.0f;
    for(size_t j=0;j<3;j++){
        if(!isfinite(o->weights[j])||o->weights[j]<0.0f||o->weights[j]>1e6f)return 0;
        sum+=o->weights[j];
    }
    return sum>0.0f&&isfinite(o->alpha_weight)&&o->alpha_weight>=0.0f&&o->alpha_weight<=1e6f;
}
static inline cc_vec3 cc_plan_feature(const cc_plan *p,cc_rgb8 c){
    cc_vec3 v=cc_transform_lut(c,p->space,p->linear);
    v.x*=p->scale[0];v.y*=p->scale[1];v.z*=p->scale[2];return v;
}
static inline cc_status cc_init_impl(cc_plan *p,const cc_rgb8 *pal,const cc_rgba8 *rgba,size_t n,const cc_options *o){
    if(!p||(!pal&&!rgba)||n==0||n>CC_MAX_COLORS||!cc_options_valid(o))return CC_EINVAL;
    if(!cc_backend_available(o->backend))return CC_EUNSUPPORTED;
    memset(p,0,sizeof(*p));
    p->count=n;p->space=o->space;p->backend=o->backend==CC_AUTO?cc_detect_backend():o->backend;
    /* Short scans do not amortize wide horizontal reductions. Conservative
     * heuristic, not a hardware autotuner; forced backend overrides it. */
    if(o->backend==CC_AUTO){
        if(n<4)p->backend=CC_SCALAR;
        else if(n<16&&cc_backend_available(CC_SSE2))p->backend=CC_SSE2;
    }
    p->rgba=rgba?1u:0u;p->alpha_scale=rgba?sqrtf(o->alpha_weight):0.0f;
    for(size_t i=0;i<3;i++)p->scale[i]=sqrtf(o->weights[i]);
    for(size_t i=0;i<256;i++)p->linear[i]=cc_decode((float)i/255.0f);
    for(size_t i=0;i<n;i++){
        cc_rgb8 c;
        if(rgba){c.r=rgba[i].r;c.g=rgba[i].g;c.b=rgba[i].b;p->alpha[i]=rgba[i].a;}
        else{c=pal[i];p->alpha[i]=255;}
        p->colors[i]=c;
        cc_vec3 v=cc_plan_feature(p,c);
        p->x[i]=v.x;p->y[i]=v.y;p->z[i]=v.z;p->a[i]=((float)p->alpha[i]/255.0f)*p->alpha_scale;
    }
    return CC_OK;
}
/* Initialize from exactly count colors (1..256). Copies palette/options;
 * natural cc_plan alignment, disjoint buffers, no retained pointers.
 * Failure leaves plan untouched. NULL options selects defaults.
 * Do not mutate/reinitialize while readers use the plan. */
static inline cc_status cc_plan_init(cc_plan *p,const cc_rgb8 *palette,size_t count,const cc_options *options){
    cc_options def=cc_default_options();
    return cc_init_impl(p,palette,NULL,count,options?options:&def);
}
/* Same as RGB init, but independently weighted straight alpha. RGB lookups
 * on RGBA plans assume opaque query; alpha premultiplication is intentionally
 * NOT implicit. Use explicit linear compositing first if desired. */
static inline cc_status cc_plan_init_rgba(cc_plan *p,const cc_rgba8 *palette,size_t count,const cc_options *options){
    cc_options def=cc_default_options();
    return cc_init_impl(p,NULL,palette,count,options?options:&def);
}
static inline int cc_plan_valid(const cc_plan *p){return p&&p->count>0&&p->count<=CC_MAX_COLORS;}
static inline float cc_query_dist(const cc_plan *p,size_t i,cc_vec3 v,float a){
    float x=p->x[i]-v.x,y=p->y[i]-v.y,z=p->z[i]-v.z,w=p->a[i]-a;
    return ((x*x+y*y)+z*z)+w*w;
}
static inline void cc_consider(cc_match *best,size_t i,float d){
    if(d<best->distance2||(d==best->distance2&&i<best->index)){best->index=(uint8_t)i;best->distance2=d;}
}
static inline cc_match cc_search_scalar(const cc_plan *p,cc_vec3 v,float a){
    cc_match best={0,INFINITY};
    for(size_t i=0;i<p->count;i++)cc_consider(&best,i,cc_query_dist(p,i,v,a));
    return best;
}
#if CC_X86_SIMD
/* Per-lane minima, then lexicographic horizontal reduction. Unaligned loads
 * permit plans allocated with ordinary malloc; tails handled by scalar.
 * Use -ffp-contract=off for backend-identical tie behavior. */
__attribute__((target("sse2")))
static inline cc_match cc_search_sse2(const cc_plan *p,cc_vec3 v,float a){
    __m128 qx=_mm_set1_ps(v.x),qy=_mm_set1_ps(v.y),qz=_mm_set1_ps(v.z),qa=_mm_set1_ps(a);
    __m128 best=_mm_set1_ps(INFINITY),idx=_mm_setzero_ps(),vi=_mm_setr_ps(0,1,2,3),step=_mm_set1_ps(4);
    size_t i=0;
    for(;i+4<=p->count;i+=4){
        __m128 dx=_mm_sub_ps(_mm_loadu_ps(p->x+i),qx),dy=_mm_sub_ps(_mm_loadu_ps(p->y+i),qy);
        __m128 dz=_mm_sub_ps(_mm_loadu_ps(p->z+i),qz),da=_mm_sub_ps(_mm_loadu_ps(p->a+i),qa);
        __m128 d=_mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_mul_ps(dx,dx),_mm_mul_ps(dy,dy)),_mm_mul_ps(dz,dz)),_mm_mul_ps(da,da));
        __m128 m=_mm_cmplt_ps(d,best);
        best=_mm_or_ps(_mm_and_ps(m,d),_mm_andnot_ps(m,best));
        idx=_mm_or_ps(_mm_and_ps(m,vi),_mm_andnot_ps(m,idx));vi=_mm_add_ps(vi,step);
    }
    float ds[4],ids[4];_mm_storeu_ps(ds,best);_mm_storeu_ps(ids,idx);
    cc_match r={0,INFINITY};for(size_t j=0;j<4;j++)cc_consider(&r,(size_t)ids[j],ds[j]);
    for(;i<p->count;i++)cc_consider(&r,i,cc_query_dist(p,i,v,a));
    return r;
}
__attribute__((target("avx2")))
static inline cc_match cc_search_avx2(const cc_plan *p,cc_vec3 v,float a){
    __m256 qx=_mm256_set1_ps(v.x),qy=_mm256_set1_ps(v.y),qz=_mm256_set1_ps(v.z),qa=_mm256_set1_ps(a);
    __m256 best=_mm256_set1_ps(INFINITY),idx=_mm256_setzero_ps(),vi=_mm256_setr_ps(0,1,2,3,4,5,6,7),step=_mm256_set1_ps(8);
    size_t i=0;
    for(;i+8<=p->count;i+=8){
        __m256 dx=_mm256_sub_ps(_mm256_loadu_ps(p->x+i),qx),dy=_mm256_sub_ps(_mm256_loadu_ps(p->y+i),qy);
        __m256 dz=_mm256_sub_ps(_mm256_loadu_ps(p->z+i),qz),da=_mm256_sub_ps(_mm256_loadu_ps(p->a+i),qa);
        __m256 d=_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx,dx),_mm256_mul_ps(dy,dy)),_mm256_mul_ps(dz,dz)),_mm256_mul_ps(da,da));
        __m256 m=_mm256_cmp_ps(d,best,_CMP_LT_OQ);
        best=_mm256_blendv_ps(best,d,m);idx=_mm256_blendv_ps(idx,vi,m);vi=_mm256_add_ps(vi,step);
    }
    float ds[8],ids[8];_mm256_storeu_ps(ds,best);_mm256_storeu_ps(ids,idx);
    cc_match r={0,INFINITY};for(size_t j=0;j<8;j++)cc_consider(&r,(size_t)ids[j],ds[j]);
    for(;i<p->count;i++)cc_consider(&r,i,cc_query_dist(p,i,v,a));
    return r;
}
__attribute__((target("avx512f")))
static inline cc_match cc_search_avx512(const cc_plan *p,cc_vec3 v,float a){
    __m512 qx=_mm512_set1_ps(v.x),qy=_mm512_set1_ps(v.y),qz=_mm512_set1_ps(v.z),qa=_mm512_set1_ps(a);
    __m512 best=_mm512_set1_ps(INFINITY),idx=_mm512_setzero_ps();
    __m512 vi=_mm512_setr_ps(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),step=_mm512_set1_ps(16);
    size_t i=0;
    for(;i+16<=p->count;i+=16){
        __m512 dx=_mm512_sub_ps(_mm512_loadu_ps(p->x+i),qx),dy=_mm512_sub_ps(_mm512_loadu_ps(p->y+i),qy);
        __m512 dz=_mm512_sub_ps(_mm512_loadu_ps(p->z+i),qz),da=_mm512_sub_ps(_mm512_loadu_ps(p->a+i),qa);
        __m512 d=_mm512_add_ps(_mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(dx,dx),_mm512_mul_ps(dy,dy)),_mm512_mul_ps(dz,dz)),_mm512_mul_ps(da,da));
        __mmask16 m=_mm512_cmp_ps_mask(d,best,_CMP_LT_OQ);
        best=_mm512_mask_mov_ps(best,m,d);idx=_mm512_mask_mov_ps(idx,m,vi);vi=_mm512_add_ps(vi,step);
    }
    float minimum=_mm512_reduce_min_ps(best);
    __mmask16 equal=_mm512_cmp_ps_mask(best,_mm512_set1_ps(minimum),_CMP_EQ_OQ);
    float first=_mm512_reduce_min_ps(_mm512_mask_mov_ps(_mm512_set1_ps(256.0f),equal,idx));
    cc_match r={(uint8_t)first,minimum};
    for(;i<p->count;i++)cc_consider(&r,i,cc_query_dist(p,i,v,a));
    return r;
}
#endif
#if CC_ARM_SIMD
static inline cc_match cc_search_neon(const cc_plan *p,cc_vec3 v,float a){
    float32x4_t qx=vdupq_n_f32(v.x),qy=vdupq_n_f32(v.y),qz=vdupq_n_f32(v.z),qa=vdupq_n_f32(a);
    const float lanes[4]={0,1,2,3};
    float32x4_t best=vdupq_n_f32(INFINITY),idx=vdupq_n_f32(0),vi=vld1q_f32(lanes),step=vdupq_n_f32(4);
    size_t i=0;
    for(;i+4<=p->count;i+=4){
        float32x4_t dx=vsubq_f32(vld1q_f32(p->x+i),qx),dy=vsubq_f32(vld1q_f32(p->y+i),qy);
        float32x4_t dz=vsubq_f32(vld1q_f32(p->z+i),qz),da=vsubq_f32(vld1q_f32(p->a+i),qa);
        float32x4_t d=vaddq_f32(vaddq_f32(vaddq_f32(vmulq_f32(dx,dx),vmulq_f32(dy,dy)),vmulq_f32(dz,dz)),vmulq_f32(da,da));
        uint32x4_t m=vcltq_f32(d,best);
        best=vbslq_f32(m,d,best);idx=vbslq_f32(m,vi,idx);vi=vaddq_f32(vi,step);
    }
    float ds[4],ids[4];vst1q_f32(ds,best);vst1q_f32(ids,idx);
    cc_match r={0,INFINITY};for(size_t j=0;j<4;j++)cc_consider(&r,(size_t)ids[j],ds[j]);
    for(;i<p->count;i++)cc_consider(&r,i,cc_query_dist(p,i,v,a));
    return r;
}
#endif
static inline cc_match cc_search(const cc_plan *p,cc_vec3 v,float a){
    switch(p->backend){
#if CC_X86_SIMD
    case CC_SSE2:return cc_search_sse2(p,v,a);
    case CC_AVX2:return cc_search_avx2(p,v,a);
    case CC_AVX512:return cc_search_avx512(p,v,a);
#endif
#if CC_ARM_SIMD
    case CC_NEON:return cc_search_neon(p,v,a);
#endif
    default:return cc_search_scalar(p,v,a);
    }
}
/* Exact nearest palette entry; ties choose lowest original index. No
 * approximate Morton window. Valid initialized plan, output not aliased.
 * All lookup APIs are allocation-free and concurrently read-only. */
static inline cc_status cc_quantize(const cc_plan *p,cc_rgb8 rgb,cc_match *out){
    if(!cc_plan_valid(p)||!out)return CC_EINVAL;
    *out=cc_search(p,cc_plan_feature(p,rgb),p->alpha_scale);return CC_OK;
}
static inline cc_status cc_quantize_rgba(const cc_plan *p,cc_rgba8 rgba,cc_match *out){
    if(!cc_plan_valid(p)||!out||!p->rgba)return CC_EINVAL;
    cc_rgb8 rgb={rgba.r,rgba.g,rgba.b};
    *out=cc_search(p,cc_plan_feature(p,rgb),((float)rgba.a/255.0f)*p->alpha_scale);return CC_OK;
}
/* n RGB samples -> n byte indices. Buffers disjoint and valid lengths;
 * zero count accepts null buffers; cap is output elements. Failure writes
 * nothing. OpenMP optional, stateless per pixel. */
static inline cc_status cc_quantize_batch(const cc_plan *p,const cc_rgb8 *in,size_t n,uint8_t *out,size_t cap){
    if(!cc_plan_valid(p)||n>SIZE_MAX/sizeof(*in)||(n&&(!in||!out)))return CC_EINVAL;
    if(cap<n)return CC_ECAP;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) if(n>=65536)
#endif
    for(size_t i=0;i<n;i++)out[i]=cc_search(p,cc_plan_feature(p,in[i]),p->alpha_scale).index;
    return CC_OK;
}
/* Exact cache for repeated RGB24 inputs, never approximate. Caller-owned
 * per stream/worker, reset when plan reinitialized even at same address.
 * Plan must outlive cache binding. No concurrent cache mutation. */
typedef struct { const cc_plan *plan; uint32_t key[CC_CACHE_SIZE]; uint8_t index[CC_CACHE_SIZE]; } cc_cache;
static inline cc_status cc_cache_reset(cc_cache *cache,const cc_plan *plan){
    if(!cache||!cc_plan_valid(plan))return CC_EINVAL;
    memset(cache,0,sizeof(*cache));cache->plan=plan;return CC_OK;
}
static inline cc_status cc_quantize_cached(cc_cache *c,const cc_rgb8 *in,size_t n,uint8_t *out,size_t cap){
    if(!c||!cc_plan_valid(c->plan)||n>SIZE_MAX/sizeof(*in)||(n&&(!in||!out)))return CC_EINVAL;
    if(cap<n)return CC_ECAP;
    for(size_t i=0;i<n;i++){
        uint32_t key=((uint32_t)in[i].r<<16)|((uint32_t)in[i].g<<8)|in[i].b;
        /* mix the 24-bit RGB key; +1 reserves zero as empty */
        uint32_t z=key;z^=z>>13;z*=UINT32_C(0x85ebca6b);z^=z>>16;
        size_t slot=(size_t)z&(CC_CACHE_SIZE-1u);
        if(c->key[slot]!=key+1u){
            c->key[slot]=key+1u;c->index[slot]=cc_search(c->plan,cc_plan_feature(c->plan,in[i]),c->plan->alpha_scale).index;
        }
        out[i]=c->index[slot];
    }
    return CC_OK;
}
/* Temporal hysteresis: use previous index only if its distance2 is within
 * max_extra of exact best for CURRENT input. No accumulated source drift.
 * Previous indices must refer to this palette epoch; invalid ones are
 * ignored. prev may equal out (exact alias) or be NULL for full search.
 * Returns retained count when non-NULL. Input/other outputs disjoint.
 * max_extra is squared weighted distance units, finite/nonnegative. */
static inline cc_status cc_quantize_temporal(const cc_plan *p,const cc_rgb8 *in,size_t n,
    const uint8_t *prev,float max_extra,uint8_t *out,size_t cap,size_t *retained){
    if(!cc_plan_valid(p)||n>SIZE_MAX/sizeof(*in)||(n&&(!in||!out))||!isfinite(max_extra)||max_extra<0.0f)return CC_EINVAL;
    if(cap<n)return CC_ECAP;
    size_t kept=0;
#if defined(_OPENMP)
    #pragma omp parallel for schedule(static) reduction(+:kept) if(n>=65536)
#endif
    for(size_t i=0;i<n;i++){
        cc_vec3 q=cc_plan_feature(p,in[i]);
        int valid_prev=prev&&prev[i]<p->count;
        float old=valid_prev?cc_query_dist(p,prev[i],q,p->alpha_scale):INFINITY;
        /* The exact optimum is nonnegative. If old alone meets the error
         * budget, retention is provably safe without scanning the palette. */
        if(valid_prev&&old<=max_extra){out[i]=prev[i];kept++;continue;}
        cc_match m=cc_search(p,q,p->alpha_scale);
        if(valid_prev&&old-m.distance2<=max_extra){m.index=prev[i];kept++;}
        out[i]=m.index;
    }
    if(retained)*retained=kept;
    return CC_OK;
}

/* ===== Weighted histogram palette training ============================== */
typedef enum { CC_MEDIAN_CUT=0, CC_KMEANS } cc_algorithm;
typedef struct { cc_space space; cc_algorithm algorithm; unsigned iterations; } cc_palette_options;
typedef struct { size_t count; unsigned iterations; double distortion; } cc_palette_stats;
typedef struct {
    double weight, sum[3];
    cc_vec3 feature;
    uint32_t key;
} cc_bin;
typedef struct { size_t lo,hi; } cc_box;
typedef struct {
    cc_bin bins[CC_HIST_BINS];
    cc_box boxes[CC_MAX_COLORS];
    cc_rgb8 colors[CC_MAX_COLORS];
    cc_vec3 centers[CC_MAX_COLORS];
    double mass[CC_MAX_COLORS], sums[CC_MAX_COLORS][3];
    float linear[256];
} cc_palette_workspace;
/* Workspace is naturally aligned and reusable; allocate sizeof once.
 * Histogram 5 bits/channel (32768 bins), stores actual weighted sums, not
 * bin centers. Training approximates input by weighted bin representatives.
 * Quantization of final palette is exact. */
static inline size_t cc_palette_workspace_bytes(void){return sizeof(cc_palette_workspace);}
static inline cc_palette_options cc_default_palette_options(void){
    cc_palette_options o={CC_OKLAB,CC_KMEANS,12};return o;
}
static inline float cc_component(cc_vec3 v,unsigned axis){return axis==0?v.x:axis==1?v.y:v.z;}
static inline int cc_bin_less(const cc_bin *a,const cc_bin *b,unsigned axis){
    float x=cc_component(a->feature,axis),y=cc_component(b->feature,axis);
    return x<y||(x==y&&a->key<b->key);
}
static inline void cc_bin_swap(cc_bin *a,cc_bin *b){cc_bin t=*a;*a=*b;*b=t;}
static inline void cc_sift(cc_bin *b,size_t root,size_t n,unsigned axis){
    while(root<n/2){
        size_t child=root*2+1;
        if(child+1<n&&cc_bin_less(b+child,b+child+1,axis))child++;
        if(!cc_bin_less(b+root,b+child,axis))break;
        cc_bin_swap(b+root,b+child);root=child;
    }
}
static inline void cc_bin_sort(cc_bin *b,size_t n,unsigned axis){
    for(size_t i=n/2;i>0;i--)cc_sift(b,i-1,n,axis);
    for(size_t i=n;i>1;i--){cc_bin_swap(b,b+i-1);cc_sift(b,0,i-1,axis);}
}
static inline double cc_box_stats(const cc_bin *b,cc_box box,unsigned *axis,double *mass,cc_vec3 *mean){
    double w=0.0,s[3]={0,0,0},s2[3]={0,0,0};
    for(size_t i=box.lo;i<box.hi;i++){
        double m=b[i].weight;w+=m;
        for(unsigned d=0;d<3;d++){double v=(double)cc_component(b[i].feature,d);s[d]+=m*v;s2[d]+=m*v*v;}
    }
    double best=-1.0;*axis=0;*mass=w;
    for(unsigned d=0;d<3;d++){double v=s2[d]-s[d]*s[d]/w;if(v>best){best=v;*axis=d;}}
    mean->x=(float)(s[0]/w);mean->y=(float)(s[1]/w);mean->z=(float)(s[2]/w);
    return best;
}
static inline size_t cc_hist_build(cc_palette_workspace *w,const cc_rgb8 *in,const float *weights,size_t n,cc_space space){
    memset(w->bins,0,sizeof(w->bins));
    for(size_t j=0;j<256;j++)w->linear[j]=cc_decode((float)j/255.0f);
    for(size_t i=0;i<n;i++){
        double m=weights?(double)weights[i]:1.0;if(m==0.0)continue;
        cc_rgb8 c=in[i];
        uint32_t key=((uint32_t)(c.r>>3)<<10)|((uint32_t)(c.g>>3)<<5)|(uint32_t)(c.b>>3);
        cc_bin *b=&w->bins[key];
        b->weight+=m;b->sum[0]+=m*(double)c.r;b->sum[1]+=m*(double)c.g;b->sum[2]+=m*(double)c.b;b->key=key;
    }
    size_t k=0;
    for(size_t i=0;i<CC_HIST_BINS;i++)if(w->bins[i].weight>0.0){
        cc_bin b=w->bins[i];double m=b.weight;
        cc_rgb8 c={(uint8_t)fmin(255.0,floor(b.sum[0]/m+0.5)),(uint8_t)fmin(255.0,floor(b.sum[1]/m+0.5)),(uint8_t)fmin(255.0,floor(b.sum[2]/m+0.5))};
        b.feature=cc_transform_lut(c,space,w->linear);
        w->bins[k++]=b;
    }
    return k;
}
static inline size_t cc_median_seed(cc_palette_workspace *w,size_t bins,size_t target,cc_space space){
    size_t k=1;w->boxes[0].lo=0;w->boxes[0].hi=bins;
    while(k<target){
        size_t best=k;double priority=-1.0,mass=0.0;unsigned axis=0;
        for(size_t i=0;i<k;i++){
            cc_box box=w->boxes[i];if(box.hi-box.lo<2)continue;
            unsigned a;double m;cc_vec3 mean;
            double e=cc_box_stats(w->bins,box,&a,&m,&mean);
            if(e>priority){priority=e;best=i;mass=m;axis=a;}
        }
        if(best==k)break;
        cc_box box=w->boxes[best];
        cc_bin_sort(w->bins+box.lo,box.hi-box.lo,axis);
        double m=0.0;size_t mid=box.lo;
        do{m+=w->bins[mid++].weight;}while(mid<box.hi-1&&m<mass*0.5);
        w->boxes[best].hi=mid;w->boxes[k].lo=mid;w->boxes[k].hi=box.hi;k++;
    }
    for(size_t i=0;i<k;i++){
        unsigned a;double m;cc_vec3 v;cc_box box=w->boxes[i];
        (void)cc_box_stats(w->bins,box,&a,&m,&v);
        if(box.hi-box.lo==1){
            const cc_bin *b=&w->bins[box.lo];
            cc_rgb8 c={(uint8_t)fmin(255.0,floor(b->sum[0]/b->weight+0.5)),(uint8_t)fmin(255.0,floor(b->sum[1]/b->weight+0.5)),(uint8_t)fmin(255.0,floor(b->sum[2]/b->weight+0.5))};
            w->colors[i]=c;
        }else w->colors[i]=cc_inverse(v,space);
        w->centers[i]=cc_transform_lut(w->colors[i],space,w->linear);
    }
    return k;
}
static inline size_t cc_nearest_features(const cc_vec3 *centers,size_t k,cc_vec3 v,float *dist){
    size_t best=0;float d=INFINITY;
    for(size_t j=0;j<k;j++){float e=cc_dist3(centers[j],v);if(e<d){d=e;best=j;}}
    *dist=d;return best;
}
static inline double cc_palette_assign(cc_palette_workspace *w,size_t bins,size_t k){
    memset(w->mass,0,sizeof(w->mass));memset(w->sums,0,sizeof(w->sums));
    double total=0.0;
    for(size_t i=0;i<bins;i++){
        const cc_bin *b=&w->bins[i];float d;size_t j=cc_nearest_features(w->centers,k,b->feature,&d);
        double m=b->weight;total+=m*(double)d;
        w->mass[j]+=m;w->sums[j][0]+=m*(double)b->feature.x;w->sums[j][1]+=m*(double)b->feature.y;w->sums[j][2]+=m*(double)b->feature.z;
    }
    return total;
}
/* Build up to requested colors. Optional per-sample nonnegative finite
 * float weights (zero ignored); all-zero invalid. Output capacity >=
 * requested. Caller owns workspace (natural alignment), no allocations.
 * Results may have fewer colors if histogram has fewer occupied bins.
 * Palette/stats untouched on validation failure. Workspace may change.
 * K-means accepts projected centroid only if cluster SSE cannot increase
 * (in selected coordinate space); empty clusters retain prior color.
 * stats.distortion is weighted mean squared distance of bin reps. */
static inline cc_status cc_palette_build(cc_palette_workspace *w,const cc_rgb8 *in,size_t n,
    const float *weights,size_t requested,const cc_palette_options *options,cc_rgb8 *out,size_t cap,cc_palette_stats *stats){
    cc_palette_options def=cc_default_palette_options();const cc_palette_options *o=options?options:&def;
    if(!w||!in||!out||!stats||!n||n>SIZE_MAX/sizeof(*in)||(weights&&n>SIZE_MAX/sizeof(*weights))||
       !requested||requested>CC_MAX_COLORS||!cc_space_valid(o->space)||o->algorithm<CC_MEDIAN_CUT||o->algorithm>CC_KMEANS||o->iterations>1000u)return CC_EINVAL;
    if(cap<requested)return CC_ECAP;
    if(weights){int positive=0;for(size_t i=0;i<n;i++){if(!isfinite(weights[i])||weights[i]<0.0f)return CC_EINVAL;if(weights[i]>0.0f)positive=1;}if(!positive)return CC_EINVAL;}
    size_t bins=cc_hist_build(w,in,weights,n,o->space);if(!bins)return CC_ENUMERIC;
    size_t k=cc_median_seed(w,bins,requested,o->space);
    unsigned iter=0;
    if(o->algorithm==CC_KMEANS){
        for(;iter<o->iterations;iter++){
            (void)cc_palette_assign(w,bins,k);int changed=0;
            for(size_t j=0;j<k;j++)if(w->mass[j]>0.0){
                double m=w->mass[j];cc_vec3 mean={(float)(w->sums[j][0]/m),(float)(w->sums[j][1]/m),(float)(w->sums[j][2]/m)};
                cc_rgb8 c=cc_inverse(mean,o->space);
                cc_vec3 q=cc_transform_lut(c,o->space,w->linear);
                if(cc_dist3(q,mean)<=cc_dist3(w->centers[j],mean)&&!cc_rgb_equal(c,w->colors[j])){
                    w->colors[j]=c;w->centers[j]=q;changed=1;
                }
            }
            if(!changed){iter++;break;}
        }
    }
    double distortion=cc_palette_assign(w,bins,k),mass=0.0;
    for(size_t i=0;i<bins;i++)mass+=w->bins[i].weight;
    if(!isfinite(distortion)||!isfinite(mass)||!(mass>0.0))return CC_ENUMERIC;
    memcpy(out,w->colors,k*sizeof(*out));
    stats->count=k;stats->iterations=iter;stats->distortion=distortion/mass;return CC_OK;
}

/* ===== Stable palette identity via minimum-cost assignment ============== */
typedef struct {
    double u[CC_MAX_COLORS+1],v[CC_MAX_COLORS+1],minv[CC_MAX_COLORS+1];
    size_t p[CC_MAX_COLORS+1],way[CC_MAX_COLORS+1];
    uint8_t used[CC_MAX_COLORS+1];
    cc_vec3 old[CC_MAX_COLORS],next[CC_MAX_COLORS];
} cc_align_workspace;
/* Reorder new palette into old index slots, minimizing total squared
 * selected-space movement (Hungarian algorithm, O(k^3)). Equal lengths
 * 1..256. Output indices map old slot -> input new index. All arrays
 * disjoint; no allocations, natural workspace alignment. Does not mutate
 * or blend colors; caller applies new epoch and resets lookup cache. */
static inline cc_status cc_palette_align(cc_align_workspace *w,const cc_rgb8 *old,const cc_rgb8 *next,
    size_t n,cc_space space,cc_rgb8 *out,size_t cap,uint8_t *permutation){
    if(!w||!old||!next||!out||!n||n>CC_MAX_COLORS||!cc_space_valid(space))return CC_EINVAL;
    if(cap<n)return CC_ECAP;
    memset(w,0,sizeof(*w));
    for(size_t i=0;i<n;i++){w->old[i]=cc_transform_lut(old[i],space,NULL);w->next[i]=cc_transform_lut(next[i],space,NULL);}
    for(size_t i=1;i<=n;i++){
        w->p[0]=i;size_t j0=0;
        for(size_t j=0;j<=n;j++){w->minv[j]=INFINITY;w->used[j]=0;}
        do{
            w->used[j0]=1;size_t i0=w->p[j0],j1=0;double delta=INFINITY;
            for(size_t j=1;j<=n;j++)if(!w->used[j]){
                double cur=(double)cc_dist3(w->old[i0-1],w->next[j-1])-w->u[i0]-w->v[j];
                if(cur<w->minv[j]){w->minv[j]=cur;w->way[j]=j0;}
                if(w->minv[j]<delta){delta=w->minv[j];j1=j;}
            }
            for(size_t j=0;j<=n;j++){
                if(w->used[j]){w->u[w->p[j]]+=delta;w->v[j]-=delta;}
                else w->minv[j]-=delta;
            }
            j0=j1;
        }while(w->p[j0]!=0);
        do{size_t j1=w->way[j0];w->p[j0]=w->p[j1];j0=j1;}while(j0);
    }
    for(size_t j=1;j<=n;j++){
        size_t i=w->p[j]-1;out[i]=next[j-1];if(permutation)permutation[i]=(uint8_t)(j-1);
    }
    return CC_OK;
}

/* ===== Caller-owned Stucki diffusion ==================================== */
typedef enum { CC_DITHER_FLOAT=0, CC_DITHER_Q8 } cc_dither_mode;
/* Scratch in int32_t elements; same storage size for float mode (uses
 * bytewise memcpy to avoid effective-type violations). More precisely,
 * use cc_dither_workspace_bytes and naturally aligned void storage. */
static inline size_t cc_dither_workspace_bytes(size_t width){
    /* 3 rows * width * 3 channels; use 4-byte minimum element size. */
    size_t elem=sizeof(float)>sizeof(int32_t)?sizeof(float):sizeof(int32_t);
    return width&&width<=SIZE_MAX/9u/elem?width*9u*elem:0;
}
static inline float cc_load_f(const unsigned char *s,size_t i){float v;memcpy(&v,s+i*sizeof(v),sizeof(v));return v;}
static inline void cc_store_f(unsigned char *s,size_t i,float v){memcpy(s+i*sizeof(v),&v,sizeof(v));}
static inline int32_t cc_load_i(const unsigned char *s,size_t i){int32_t v;memcpy(&v,s+i*sizeof(v),sizeof(v));return v;}
static inline void cc_store_i(unsigned char *s,size_t i,int32_t v){memcpy(s+i*sizeof(v),&v,sizeof(v));}
static inline int32_t cc_clamp_i(int32_t x,int32_t hi){return x>hi?hi:x< -hi?-hi:x;}
static inline int32_t cc_round_div(int32_t x,int32_t d){return x<0?-((-x+d/2)/d):(x+d/2)/d;}
/* Serpentine Stucki diffusion in encoded RGB8 error domain. Input is
 * contiguous width*height; sizes in elements, workspace capacity bytes.
 * Q8 uses int32_t with signed symmetric rounding and bounded residual;
 * float mode uses explicit clamp. Scratch reset each frame; no allocation.
 * All input/output/scratch disjoint, no alignment beyond byte requirement.
 * Alpha not diffused. */
static inline cc_status cc_quantize_dither(const cc_plan *p,const cc_rgb8 *in,size_t in_count,
    size_t width,size_t height,cc_dither_mode mode,void *workspace,size_t ws_bytes,uint8_t *out,size_t out_cap){
    size_t needed=cc_dither_workspace_bytes(width);
    if(!cc_plan_valid(p)||p->rgba||!in||!out||!workspace||!needed||!height||width>SIZE_MAX/height||
       width*height>SIZE_MAX/sizeof(*in)||(mode!=CC_DITHER_FLOAT&&mode!=CC_DITHER_Q8))return CC_EINVAL;
    size_t n=width*height;if(in_count<n||out_cap<n||ws_bytes<needed)return CC_ECAP;
    unsigned char *buf=(unsigned char *)workspace;
    /* Zero using typed stores: ISO C does not guarantee all-bits-zero float. */
    for(size_t i=0;i<9u*width;i++){if(mode==CC_DITHER_Q8)cc_store_i(buf,i,0);else cc_store_f(buf,i,0.0f);}
    const int dx[12]={1,2,-2,-1,0,1,2,-2,-1,0,1,2};
    const unsigned dy[12]={0,0,1,1,1,1,1,2,2,2,2,2};
    const int weight[12]={8,4,2,4,8,4,2,1,2,4,2,1};
    for(size_t y=0;y<height;y++){
        size_t row=y%3u;int reverse=(int)(y&1u);
        for(size_t step=0;step<width;step++){
            size_t x=reverse?width-1u-step:step,idx=y*width+x;
            uint8_t input[3]={in[idx].r,in[idx].g,in[idx].b},value[3];float f[3]={0,0,0};int32_t q[3]={0,0,0};
            for(size_t c=0;c<3;c++){
                size_t off=(row*width+x)*3+c;
                if(mode==CC_DITHER_Q8){
                    int32_t z=(int32_t)input[c]*256+cc_load_i(buf,off);
                    q[c]=z<0?0:z>65280?65280:z;value[c]=(uint8_t)((q[c]+128)/256);
                }else{
                    float z=(float)input[c]+cc_load_f(buf,off);
                    f[c]=fminf(255.0f,fmaxf(0.0f,z));value[c]=(uint8_t)(f[c]+0.5f);
                }
            }
            cc_rgb8 color={value[0],value[1],value[2]};
            uint8_t at=cc_search(p,cc_plan_feature(p,color),0.0f).index;out[idx]=at;
            cc_rgb8 dest=p->colors[at];uint8_t pc[3]={dest.r,dest.g,dest.b};
            for(size_t j=0;j<12;j++){
                int d=reverse?-dx[j]:dx[j];size_t nx;
                if(d<0){size_t delta=(size_t)(-d);if(x<delta)continue;nx=x-delta;}
                else{size_t delta=(size_t)d;if(delta>=width-x)continue;nx=x+delta;}
                if((size_t)dy[j]>=height-y)continue;
                size_t target=((row+(size_t)dy[j])%3u*width+nx)*3u;
                for(size_t c=0;c<3;c++){
                    size_t off=target+c;
                    if(mode==CC_DITHER_Q8){
                        int32_t error=q[c]-(int32_t)pc[c]*256;
                        int32_t z=cc_load_i(buf,off)+cc_round_div(error*(int32_t)weight[j],42);
                        cc_store_i(buf,off,cc_clamp_i(z,65280));
                    }else{
                        float z=cc_load_f(buf,off)+(f[c]-(float)pc[c])*(float)weight[j]/42.0f;
                        cc_store_f(buf,off,fminf(255.0f,fmaxf(-255.0f,z)));
                    }
                }
            }
        }
        for(size_t i=0;i<width*3;i++){
            size_t off=row*width*3+i;
            if(mode==CC_DITHER_Q8)cc_store_i(buf,off,0);else cc_store_f(buf,off,0.0f);
        }
    }
    return CC_OK;
}
/* RGB8 reconstruction MSE; length checked against runtime palette count.
 * Zero pixels invalid; out untouched on error. */
static inline cc_status cc_mse(const cc_plan *p,const cc_rgb8 *in,const uint8_t *indices,size_t n,double *out){
    if(!cc_plan_valid(p)||!in||!indices||!out||!n||n>SIZE_MAX/sizeof(*in))return CC_EINVAL;
    double total=0;
    for(size_t i=0;i<n;i++){
        if(indices[i]>=p->count)return CC_EINVAL;
        cc_rgb8 c=p->colors[indices[i]];double r=(double)in[i].r-(double)c.r,g=(double)in[i].g-(double)c.g,b=(double)in[i].b-(double)c.b;
        total+=r*r+g*g+b*b;
    }
    *out=total/((double)n*3.0);return CC_OK;
}
static inline double cc_psnr(double mse){
    return mse==0.0?INFINITY:mse>0.0?10.0*log10(65025.0/mse):NAN;
}
#ifdef __cplusplus
}
#endif
#endif
