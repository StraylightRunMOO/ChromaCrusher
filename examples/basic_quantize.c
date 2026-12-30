#include "ChromaCrusher.h"
#include <stdio.h>
int main(void) {
    cc_rgb8 palette[]={{0,0,0},{255,255,255},{255,0,0}};
    cc_plan plan;
    cc_match match;
    if(cc_plan_init(&plan,palette,3,NULL)!=CC_OK||
       cc_quantize(&plan,(cc_rgb8){240,25,10},&match)!=CC_OK)return 1;
    printf("%s: index %u, distance squared %.6g\n",cc_backend_name(plan.backend),(unsigned)match.index,(double)match.distance2);
    return 0;
}
