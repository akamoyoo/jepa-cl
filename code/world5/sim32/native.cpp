#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>
using namespace std;
struct Batch {
    mjModel* m;
    vector<mjData*> rows;
    int h;
};
struct Point {float x,y,z;};
void draw(mjModel* m, mjData* d,int h,unsigned char* rgb){
    thread_local vector<float> depth;
    depth.assign(h*h,-1e6);
    for(int i=0;i<h*h;i++){
        rgb[i*3]=26;rgb[i*3+1]=36;rgb[i*3+2]=52;
    }
    for(int g=0;g<m->ngeom;g++){
        auto R=d->geom_xmat+9*g,p=d->geom_xpos+3*g,s=m->geom_size+3*g;
        Point v[8];
        for(int i=0;i<8;i++){
            float u[3];
            for(int j=0;j<3;j++){
                u[j]=p[j];
                for(int k=0;k<3;k++) u[j]+=R[3*j+k]*s[k]*((i>>k&1)?1:-1);
            }
            float x=.94*u[0]+.341*u[1], y=-.341*u[0]+.94*u[1];
            v[i]={h*(.54f+.798f*x),h*(.57f-.798f*(.69f*y+.724f*u[2])),.69f*u[2]-.724f*y};
        }
        for(int axis=0;axis<3;axis++){
            float nx=R[axis],ny=R[3+axis],nz=R[6+axis];
            int sign=(.247*nx-.681*ny+.69*nz>0)?1:-1;
            int i=sign>0?1<<axis:0;
            Point a=v[i],b=v[i|(1<<((axis+1)%3))],c=v[i|(1<<((axis+2)%3))];
            float bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
            float det=bx*cy-by*cx;
            if(abs(det)<1e-6) continue;
            float light=.63f+.37f*max(0.f,sign*(-.34f*nx-.45f*ny+.83f*nz));
            unsigned char col[3];
            for(int k=0;k<3;k++) col[k]=min(255.f,274*light*m->geom_rgba[g*4+k]);
            int x0=max(0,int(a.x+min(0.f,bx)+min(0.f,cx)));
            int x1=min(h-1,int(a.x+max(0.f,bx)+max(0.f,cx)));
            int y0=max(0,int(a.y+min(0.f,by)+min(0.f,cy)));
            int y1=min(h-1,int(a.y+max(0.f,by)+max(0.f,cy)));
            float inv=1/det;
            for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
                float dx=x+.5f-a.x,dy=y+.5f-a.y;
                float u=(dx*cy-dy*cx)*inv,w=(dy*bx-dx*by)*inv;
                if(u<0||w<0||u>1||w>1) continue;
                float z=a.z+u*(b.z-a.z)+w*(c.z-a.z);
                int idx=y*h+x;
                if(z>depth[idx]){
                    depth[idx]=z;
                    copy_n(col,3,rgb+idx*3);
                }
            }
        }
    }
}
extern "C" {
Batch* create(const char* file,int n,int h,int* size){
    char error[1024]={};
    auto m=mj_loadXML(file,nullptr,error,sizeof error);
    if(!m){fprintf(stderr,"%s\n",error);return nullptr;}
    auto env=new Batch{m,{},h};
    *size=mj_stateSize(m,mjSTATE_INTEGRATION);
    for(int i=0;i<n;i++) env->rows.push_back(mj_makeData(m));
    return env;
}
void destroy(Batch* e){
    for(auto d:e->rows) mj_deleteData(d);
    mj_deleteModel(e->m); delete e;
}
void run(Batch* e,int mode,double* buf,unsigned char* rgb,double* prop){
    auto m=e->m;
    int h=e->h,sz=mj_stateSize(m,mjSTATE_INTEGRATION);
    #pragma omp parallel for schedule(static) num_threads(2)
    for(int i=0;i<(int)e->rows.size();i++){
        auto d=e->rows[i];
        if(mode==0){
            mj_resetData(m,d);
            d->ctrl[0]=d->qpos[0]=-1;
            d->ctrl[1]=d->qpos[1]=2;
            d->ctrl[2]=d->qpos[2]=.006;
            d->qpos[4]+=buf[3*i];
            d->qpos[11]+=buf[3*i+1];
            d->qpos[18]+=buf[3*i+2];
        }else if(mode==1){
            for(int j=0;j<3;j++) d->ctrl[j]=buf[i*3+j];
            for(int j=0;j<5;j++) mj_step(m,d);
        }else if(mode==2){
            mj_getState(m,d,buf+i*sz,mjSTATE_INTEGRATION);continue;
        }else mj_setState(m,d,buf+i*sz,mjSTATE_INTEGRATION);
        mj_fwdPosition(m,d);
        copy_n(d->qpos,3,prop+i*6);copy_n(d->qvel,3,prop+i*6+3);
        draw(m,d,h,rgb+i*h*h*3);
    }
}
}
