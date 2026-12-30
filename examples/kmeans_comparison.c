#include "ChromaCrusher.h"
#include <stdio.h>
#include <stdlib.h>
int main(void){
    cc_palette_workspace *w=malloc(cc_palette_workspace_bytes());
    cc_rgb8 samples[]={{0,0,0},{20,20,30},{255,255,255},{200,220,255},{50,80,90},{100,90,10}};
    cc_rgb8 palette[3];cc_palette_stats stats;
    if(!w)return 1;
    cc_palette_options opt=cc_default_palette_options();
    cc_status s=cc_palette_build(w,samples,6,NULL,3,&opt,palette,3,&stats);
    free(w);
    if(s!=CC_OK)return 1;
    printf("%zu colors, %u iterations, histogram MSE %g\n",stats.count,stats.iterations,stats.distortion);
    return 0;
}
