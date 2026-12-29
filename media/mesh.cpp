// Deterministic software renderer. Nodes sample a moving surface, edges connect
// local neighbours, and bright tracers illustrate paths through the network.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {
using std::cos;
using std::sin;
constexpr int W = 1920, H = 1080;
constexpr float tau = 6.2831853f;

float ease(float a, float b, float t) {
    float f = std::clamp((t - a) / (b - a), 0.f, 1.f);
    return f * f * (3.f - 2.f * f);
}

struct RGB {
    float r, g, b;
    RGB operator*(float s) const { return {r*s, g*s, b*s}; }
    RGB operator+(RGB c) const { return {r+c.r, g+c.g, b+c.b}; }
    void operator+=(RGB c) { r += c.r; g += c.g; b += c.b; }
};

struct Point { float x, y, z; };
struct Node { Point p; RGB col; };

std::vector<RGB> buffer(W*H);
void dot(float x, float y, RGB col) {
    if (x < 0 || x >= W-1 || y < 0 || y >= H-1) return;
    int i = int(y)*W + int(x);
    float u = x - int(x), v = y - int(y);
    buffer[i]     += col * ((1-u)*(1-v));
    buffer[i+1]   += col * (u*(1-v));
    buffer[i+W]   += col * ((1-u)*v);
    buffer[i+W+1] += col * (u*v);
}

void flare(Point p, RGB c, float size) {
    if (p.x < -60 || p.x > W+60 || p.y < -60 || p.y > H+60) return;
    int radius = int(7*size);
    for (int j = -radius; j <= radius; ++j) {
        int y = int(p.y) + j;
        if (y < 0 || y >= H) continue;
        for (int i = -radius; i <= radius; ++i) {
            int x = int(p.x) + i;
            if (x < 0 || x >= W) continue;
            float dx = x-p.x, dy = y-p.y;
            float d = (dx*dx+dy*dy)/(size*size);
            float a = std::max(0.f, 1.f/(.3f+d)-.0203f);
            buffer[y*W+x] += c * (a*(1.f+a));
        }
    }
}

void link(Point p, Point q, RGB c, float limit) {
    float dx = q.x - p.x, dy = q.y - p.y;
    float d = std::sqrt(dx*dx+dy*dy);
    if (d > limit || d < 0.1f) return;
    int count = int(d)+1;
    for (int k = 0; k < count; ++k) {
        float f = float(k)/count;
        dot(p.x+dx*f, p.y+dy*f, c);
    }
}

struct Camera {
    float t, center, scale, ct, st, cr, sr, spin;
    Camera(float time, float zoom, float x)
        : t(time), center(x), scale(zoom) {
        float tilt = .34f+.13f*sin(t*.82f);
        float roll = -.37f;
        ct=cos(tilt); st=sin(tilt); cr=cos(roll); sr=sin(roll);
        spin = .25f*t;
    }

    Point project(float u, float v, float offset = 0) const {
        float lat = v + .06f*sin(5*u+3*v+t)*cos(v);
        float a = u + spin + .6f*sin(2*v+.4f*t);
        float r = 1.f + .045f*sin(3*u-6*v+t)*cos(v) + offset;
        float x = r*cos(lat)*cos(a), y = r*sin(lat), z = r*cos(lat)*sin(a);
        float ry = y*ct - z*st;
        float rz = y*st + z*ct;
        float f = scale/(1-rz*.185f);
        return {center+f*(cr*x-sr*ry), 540+f*(cr*ry+sr*x), rz};
    }
};

void draw(uint8_t* pixels, float t, int n, float* anchors) {
    std::fill(buffer.begin(), buffer.end(), RGB{});
    std::minstd_rand rng(1938);
    auto rand = [&]{return float(rng())/rng.max();};
    float focus=ease(2.43f,3.15f,t);
    float measure=ease(3.27f,4.13f,t);
    float closeup=ease(7.14f,7.8f,t);
    float zoom=344+208*focus-129*measure+55*closeup+18*cos(.83f*t);
    float center=1470-510*focus+415*measure-14*closeup;
    // Slow, continuous rotation as the camera follows the conversation.
    float clock=1.20f*t-.98f*std::max(0.f,t-7.05f);
    Camera camera(clock,zoom,center);
    // Absorption of violet, blue and teal pigments on white.
    const RGB purple{163,213,12}, ice{239,141,12}, pearl{179,192,55}, mint{252,84,126};
    const RGB primary = purple, secondary = ice*.72f + mint*.28f;
    // Sparse, drifting background dust.
    for (int i=0; i<3350; ++i) {
        float x = rand()*W, y = rand()*H, speed = rand();
        x = std::fmod(x+speed*t*5, float(W));
        dot(x, y+10*sin(.38f*t+x*.003f), pearl*(.025f+.15f*speed*speed));
    }

    const int width = 452;
    const int rows = (n + width - 1)/width;
    std::vector<Node> nodes(n);
    // Choose the same two surface vertices in a fixed reference pose on
    // every frame. The moving camera then provides their exact screen positions.
    static int sender=-1, recipient=-1;
    bool locate = sender<0;
    Camera reference(8.954f,478,1361);
    float aBest=1e9f,bBest=1e9f;

    for (int i=0; i<n; ++i) {
        float u = tau*(i%width+.84f*rand())/width;
        float w = (i/width+.85f*rand())/rows;
        float v = std::asin(2*w-1);
        float jitter = rand()-.5f;
        float offset = jitter*(rand()<.055f ? .32f : .027f);
        if (locate) {
            Point q=reference.project(u,v,offset);
            if (q.z>0) {
                float a=(q.x-1110)*(q.x-1110)+(q.y-465)*(q.y-465);
                float b=(q.x-1615)*(q.x-1615)+(q.y-647)*(q.y-647);
                if(a<aBest) { aBest=a; sender=i; }
                if(b<bBest) { bBest=b; recipient=i; }
            }
        }
        Point p = camera.project(u,v,offset);
        float pulse = .5f+.5f*cos(4*u-3*v-2*t);
        float wave = .5f+.5f*sin(6*u+4*v-t*1.2f);
        float a = (.26f+.74f*ease(-.7f,.9f,p.z))*(.45f+rand()*.96f);
        float mix = .5f+.5f*sin(2*u-2*v+.78f*t);
        mix = mix*mix*mix;
        RGB c = primary*(1-mix) + secondary*mix;
        c = (c + pearl*(.28f*wave*wave))*a;
        nodes[i] = {p,c};
        dot(p.x,p.y,c*(.85f+2.9f*pulse*pulse*pulse));
        if (i % 47 == 0) flare(p,c*(.32f+1.8f*pulse*pulse),1.25f);
        if (i % 1009 == 0) flare(p,c*(1.2f+2*pulse),3.5f);
        float line = .066f + .18f*wave*wave*wave;
        if (i%width) link(p,nodes[i-1].p,c*line,42);
        if (i>=width) link(p,nodes[i-width].p,c*line,42);
        if (i>width && i%width && i%3==0) link(p,nodes[i-width-1].p,c*(line*.72f),42);
    }

    anchors[0]=nodes[sender].p.x;
    anchors[1]=nodes[sender].p.y;
    anchors[2]=nodes[recipient].p.x;
    anchors[3]=nodes[recipient].p.y;
    float first=ease(2.83f,3.13f,t)*(1-ease(3.74f,4.5f,t));
    float activity=ease(2.85f,3.07f,t);
    const RGB gold{12,125,255}, indigo{156,225,24}, blue{255,110,10};
    if (first > 0) {
        Point origin{center,540,0};
        float radius=(t-3.0f)*827.f;
        if (radius<160) flare(origin,indigo*(first*2),25);
        for (int i=0; i<n; i+=3) {
            Point p=nodes[i].p;
            float d=std::hypot(p.x-center,p.y-540);
            float pulse=std::max(0.f,1.f-std::abs(d-radius)/95.f);
            if (pulse>0) {
                dot(p.x,p.y,indigo*(pulse*5));
                if (i%51==0) flare(p,(i%2?blue:gold)*pulse,3.2f);
            }
        }
    }
    // Each temporary ray starts and ends at projected node coordinates.
    // A moving head lights the destination. The connection then dissipates.
    const int channels = t<4.f ? 44 : 19;
    if (activity>0) {
        for (int i=0; i<channels; ++i) {
            float cycle=(t-3.02f)*1.65f - (i%7)*.091f;
            if (cycle<0) continue;
            int k=int(cycle);
            float u=cycle-k;
            Point start=nodes[(1237*i+5231*k+907)%n].p;
            Point finish=nodes[(1237*i+5231*(k+1)+907)%n].p;
            if (k==0) start={center,540,0};
            float progress=ease(.03f,.65f,u);
            float brightness=(1-closeup)*activity*(1-ease(.61f,.97f,u));
            float r=(1.45f + 1.3f*first);
            RGB pigment = i%5==0 ? gold : (i%2 ? indigo : blue);
            Point head{start.x+(finish.x-start.x)*progress,
                       start.y+(finish.y-start.y)*progress,0};
            float power = brightness*(.55f+.5f*first);
            for (int j=-2;j<=2;++j) {
                float weight = j==0?1.f:.12f;
                link({start.x+j,start.y,0},{head.x+j,head.y,0},pigment*(weight*power),2500);
                link({start.x,start.y+j,0},{head.x,head.y+j,0},pigment*(weight*power),2500);
            }
            flare(start,pigment*(2*brightness),r*2.25f);
            flare(head,pigment*(2.7f*brightness),r*2.9f);
            if (u>.60f) {
                float ring=(u-.6f)*95;
                for(int j=0;j<132;++j){
                    float angle=tau*j/132;
                    dot(finish.x+ring*cos(angle),finish.y+ring*sin(angle),pigment*brightness);
                }
            }
        }
    }

    // Luminous packets trace smoothly curved paths above the local links.
    for (int j=0; j<95 && activity>0; ++j) {
        const float speed = (.27f+rand()*.9f)*(j%3 ? 1 : -1);
        const float u = rand()*tau + t*speed;
        float v = rand()*tau;
        float height = .025f + rand()*.23f;
        RGB c = j%3 ? primary : secondary;
        Point prev{};
        for (int k=0;k<=100;k++) {
            float f = k/100.f;
            float a = u - f*speed*.93f;
            Point p = camera.project(a, 1.19f*sin(v+a),height);
            float strength = activity*(.16f+.84f*ease(-.6f,.8f,p.z));
            if (k==0) {
                flare(p,(c+pearl*.75f)*strength,2.5f+1.3f*sin(v));
            } else {
                link(p,prev,c*(strength*(1-f)*(1-f)*1.4f),42);
            }
            prev=p;
        }
    }

    // Tone-map density, keeping unmapped pixels pure white.

    float light=1.07f*(.31f+.69f*activity);
    float opacityScale=(1-.54f*closeup)*(1-ease(11.24f,11.63f,t));
    std::array<float,W> mask{};
    float reveal = focus*(1-measure);
    for (int x=0; x<W; ++x) {
        float side = .04f+.96f*ease(708+292*(1-focus),895+220*(1-focus),x);
        mask[x]=opacityScale*(side+(1-side)*reveal);
    }
    for (int y=0; y<H; ++y) {
        for (int x=0; x<W; ++x) {
            float opacity=mask[x];
            RGB c = buffer[y*W+x];
            float density = std::max({c.r,c.g,c.b});
            float ink=opacity*light*254.f/(169.f+density*light);
            *pixels++=uint8_t(255.5f-c.r*ink);
            *pixels++=uint8_t(255.5f-c.g*ink);
            *pixels++=uint8_t(255.5f-c.b*ink);
        }
    }
}
} // namespace

extern "C" void render(uint8_t* pixels, float t, int n, float* anchors) {
    draw(pixels,t,n,anchors);
}

// One point per paired estimate. Higher, unchanged and lower probabilities
// travel along separate bundles of helices.
extern "C" void study(uint8_t* pixels, float t, const int* counts) {
    std::fill(buffer.begin(),buffer.end(),RGB{});
    std::minstd_rand rng(98771);
    auto sample = [&]{return float(rng())/rng.max();};
    const RGB groups[]{{157,203,10},{85,72,37},{250,132,12}};
    float envelope=ease(0,.2f,t)*(1-ease(3.96f,4.24f,t));
    for(int g=0;g<3;++g) {
        for(int j=0;j<counts[g];++j) {
            float noise=sample();
            float u=std::fmod(sample()+t*(.136f+.061f*noise),1.f);
            float dir=g-1, arch=sin(tau*.5f*u);
            float split=ease(.06f,.93f,u);
            float turn=6.8f*u+tau*sample()-1.26f*t;
            float radius=(g==1 ? 73.f : 37.f)*(.34f+.66f*arch);
            float rad=radius*(.23f+.77f*std::sqrt(sample()));
            float x=836+650*u+arch*19.f*cos(turn);
            float z=rad*cos(turn);
            float y=564+dir*251*split+arch*(24*sin(6*u+t*.9f)+dir*22)
                +rad*sin(turn)+29*arch*sin(4.55f*u+2.3f*t+g*.8f)
                +(g==1?27:14)*(noise-.5f);
            float growth=ease(u*.32f,.17f+u*.32f,t);
            float smooth=ease(0,.075f,u)*(1-ease(.94f,1.f,u));
            float shine=.5f+.5f*cos(11*u-3.8f*t+g);
            float light=.46f+.50f*noise+.37f*z/radius+.52f*shine*shine;
            RGB color=groups[g]*(light*growth*smooth*(g==1?.56f:1.4f));
            dot(x,y,color*(.77f+1.12f*noise));
            if(j%163==0) flare({x,y,z},color,1.35f);
        }
    }
    for(RGB c:buffer) {
        float density=std::max({c.r,c.g,c.b});
        float scale=envelope*255.f/(169.f+density);
        *pixels++=uint8_t(255.5f-c.r*scale);
        *pixels++=uint8_t(255.5f-c.g*scale);
        *pixels++=uint8_t(255.5f-c.b*scale);
    }
}
