#include "ChromaCrusher.h"
#include <stdio.h>
int main(void){
    cc_rgb8 palette[]={{0,0,0},{255,255,255}};
    cc_rgb8 frame[]={{150,150,150},{220,220,220}};
    uint8_t prev[]={0,1},next[2];size_t retained;
    cc_plan plan;
    if(cc_plan_init(&plan,palette,2,NULL)!=CC_OK||
       cc_quantize_temporal(&plan,frame,2,prev,0.002f,next,2,&retained)!=CC_OK)return 1;
    printf("retained %zu/2, indices %u %u\n",retained,(unsigned)next[0],(unsigned)next[1]);
    return 0;
}
