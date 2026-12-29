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
    bool globe;
    Camera(float time, bool second, float zoom, float x, float end)
        : t(time), center(x), scale(zoom), globe(second) {
        float tilt = globe ? .34f+.13f*sin(t*.82f) : .82f+.23f*sin(t*.80f);
        float roll = globe ? -.37f : -.45f+.17f*sin(t*.52f);
        tilt += (0.13f-tilt)*end;
        roll *= 1-end;
        ct=cos(tilt); st=sin(tilt); cr=cos(roll); sr=sin(roll);
        spin = .25f*t;
    }

    Point project(float u, float v, float offset = 0) const {
        float x,y,z;
        if (globe) {
            float lat = v + .06f*sin(5*u+3*v+t)*cos(v);
            float a = u + spin + .6f*sin(2*v+.4f*t);
            float r = 1.f + .045f*sin(3*u-6*v+t)*cos(v) + offset;
            x = r*cos(lat)*cos(a);
            y = r*sin(lat);
            z = r*cos(lat)*sin(a);
        } else {
            float a = u + spin;
            float b = v + u*3 - t*.59f;
            float tube = .327f+.066f*cos(3*u+t*.3f)+.024f*sin(5*v+u*9)+offset;
            float r = .806f + tube*cos(b);
            x = r*cos(a);
            y = r*sin(a);
            z = tube*sin(b)+.135f*sin(u*3+t*.26f);
        }
        float ry = y*ct - z*st;
        float rz = y*st + z*ct;
        float f = scale/(1-rz*.185f);
        return {center+f*(cr*x-sr*ry), 540+f*(cr*ry+sr*x), rz};
    }
};

void draw(uint8_t* pixels, float t, int n, bool globe) {
    std::fill(buffer.begin(), buffer.end(), RGB{});
    std::minstd_rand rng(1938);
    auto rand = [&]{return float(rng())/rng.max();};
    float change = ease(13.48f,14.28f,t)*(1-ease(14.28f,15.05f,t));
    float board = ease(18.73f,19.75f,t)*(1-ease(34.45f,35.4f,t));
    float end = ease(34.55f,35.68f,t);
    float focus = ease(4.45f,5.85f,t);
    float measure = ease(8.f,9.6f,t);
    float zoom = (globe ? 435.f : 454.f) + 30*cos(t*.49f);
    zoom += 1310*change + 970*board + 185*end + (110*focus-98)*(1-measure);
    zoom += 100*ease(5.5f,7.9f,t)*(1-measure);
    float center = 1450-490*focus+360*measure-360*end;
    Camera camera(t, globe, zoom, center, end);
    // Absorption of violet, blue and teal pigments on white.
    const RGB purple{163,213,12}, ice{239,141,12}, pearl{179,192,55}, mint{252,84,126};
    const RGB primary = globe ? ice : purple, secondary = globe ? mint : ice;
    // Sparse, drifting background dust.
    for (int i=0; i<3350; ++i) {
        float x = rand()*W, y = rand()*H, speed = rand();
        x = std::fmod(x+speed*t*5, float(W));
        dot(x, y+10*sin(.38f*t+x*.003f), pearl*(.025f+.15f*speed*speed));
    }

    const int width = globe ? 452 : 320;
    const int rows = (n + width - 1)/width;
    std::vector<Node> nodes(n);
    for (int i=0; i<n; ++i) {
        float u = tau*(i%width+.84f*rand())/width;
        float w = (i/width+.85f*rand())/rows;
        float v = globe ? std::asin(2*w-1) : tau*w;
        float jitter = rand()-.5f;
        float offset = jitter*(rand()<.055f ? .32f : .027f);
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

    // The question collapses into the centre at t=5.6. An excitation
    // front propagates across the mesh before the per-node traffic begins.
    float first = ease(5.25f,5.78f,t)*(1-ease(8.15f,9.35f,t));
    float activity = ease(5.24f,5.66f,t);
    const RGB gold{12,125,255}, indigo{156,225,24}, blue{255,110,10};
    if (first > 0) {
        Point origin{center,540,0};
        float radius=(t-5.62f)*395.f;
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
    const int channels = t<8.9f ? 44 : 19;
    if (activity>0) {
        for (int i=0; i<channels; ++i) {
            float cycle=(t-5.59f)*1.02f - (i%7)*.091f;
            if (cycle<0) continue;
            int k=int(cycle);
            float u=cycle-k;
            Point start=nodes[(1237*i+5231*k+907)%n].p;
            Point finish=nodes[(1237*i+5231*(k+1)+907)%n].p;
            if (k==0) start={center,540,0};
            float progress=ease(.03f,.65f,u);
            float brightness=activity*(1-ease(.61f,.97f,u));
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
            Point p = camera.project(a, globe ? 1.19f*sin(v+a) : v-2*a,height);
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
    float flash = ease(14.08f,14.28f,t)*(1-ease(14.28f,14.59f,t));
    float light = (globe ? 1.08f : 1.39f)*(1-board)*(1-.29f*end)*(1-flash);
    light *= .31f + .69f*activity;
    std::array<float,W> mask{};
    float reveal = focus*(1-measure);
    for (int x=0; x<W; ++x) {
        float side = .04f+.96f*ease(708+292*(1-focus),895+220*(1-focus),x);
        mask[x]=side+(1-side)*reveal;
    }
    for (int y=0; y<H; ++y) {
        for (int x=0; x<W; ++x) {
            float opacity=mask[x];
            if (end>0) {
                float dx = (x-center)/zoom, dy = (y-540)/zoom;
                opacity += (ease(.33f,.62f,dx*dx+dy*dy)-opacity)*end;
            }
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

extern "C" void render(uint8_t* pixels, float t, int n, bool globe) {
    draw(pixels,t,n,globe);
}

// The forecast grid has one point per answer. Keep the same point identities
// while the three bands of the Spool mark assemble in perspective.
extern "C" void study(uint8_t* pixels, float t, int above, int even, int below) {
    const int n = above + even + below;
    std::fill(buffer.begin(), buffer.end(), RGB{});
    const RGB yes{152,203,32}, tie{80,74,50}, no{251,150,56};
    const RGB iris{157,202,9}, sky{247,127,17}, teal{248,98,103};
    float morph = ease(4.59f, 6.04f, t);
    float envelope = ease(0.f, .31f, t)*(1-ease(10.19f, 10.82f, t));
    float roll = -.425f + .06f*sin(.66f*t), cr = cos(roll), sr = sin(roll);
    float tilt = .44f + .10f*sin(t*.86f);
    float ct=cos(tilt), st=sin(tilt);
    std::vector<Point> position(n);
    std::minstd_rand random(98771);
    auto sample = [&]{return float(random())/random.max();};

    for (int i=0; i<n; ++i) {
        const int band = (i / 100 + 2*(i%100))%3;
        float phase = (i%100 + (i/100)*.11f + sample()*.8f)*.01f;
        float a=tau*phase+.43f*t+.18f*band;
        float b=tau*sample()+a*2.0f-.8f*t;
        float r=29.f+5*sin(4*a+t)+13*(sample()-.5f);
        float R=371.f+r*cos(b);
        float h=210.f*(band-1)+r*sin(b)+12*sin(3*a+band+t);
        float x=R*cos(a), y=ct*h+st*R*sin(a), z=ct*R*sin(a)-st*h;
        float f=.93f/(1-z*.00033f);
        float px=1400+f*(x*cr-y*sr), py=529+f*(x*sr+y*cr);
        float gx=1090+(i%100)*6.92f, gy=219+(i/100)*6.92f;
        float reveal=ease(i*.000073f,.29f+i*.000073f,t);
        float offset=.21f*sample();
        float move=ease(4.56f+offset,5.91f+offset,t);
        float arc=4*move*(1-move);
        Point p{gx+(px-gx)*move+arc*64*sin(a),
                gy+(py-gy)*move+arc*56*cos(a)+20*(1-reveal),z};
        position[i]=p;
        if(reveal==0) continue;
        float pulse=.5f+.5f*cos(4*a+2*band-3.9f*t);
        RGB grid=i<above ? yes : (i<above+even ? tie : no);
        RGB pigment=band==0 ? iris : (band==1 ? sky : teal);
        RGB color=grid*(1-move)+pigment*(move*(.70f+.24f*z/420+.75f*pulse*pulse));
        // Anti-aliased disks. Front particles are sharper and brighter.
        float radius=2.35f+move*(.36f*z/420-.75f);
        if (p.x>4 && p.x<W-4 && p.y>4 && p.y<H-4) {
            for(int dy=-3;dy<=3;++dy) {
                for(int dx=-3;dx<=3;++dx) {
                    int sx=int(p.x+.5f)+dx, sy=int(p.y+.5f)+dy;
                    float dist=std::sqrt((p.x-sx)*(p.x-sx)+(p.y-sy)*(p.y-sy));
                    buffer[sy*W+sx]+=color*(reveal*std::clamp(radius+.5f-dist,0.f,1.f));
                }
            }
        }
        if (move>0 && i%100>2) {
            link(p,position[i-3],color*(.30f*move),100);
            if(i>=300) link(p,position[i-300],color*(.18f*move),84);
            if(i%47==0) flare(p,pigment*(move*(.45f+pulse)),1.9f);
        }
    }
    if (morph>0) {
        for(int i=0;i<15;++i) {
            float cycle=(t+i*.397f)*.94f;
            int index=int(cycle);
            float part=cycle-index;
            Point a=position[(i*1937+index*2111)%n];
            Point b=position[(i*1937+(index+1)*2111)%n];
            float u=ease(.05f,.67f,part);
            Point head{a.x+(b.x-a.x)*u,a.y+(b.y-a.y)*u,0};
            float power=morph*(1-ease(.66f,.99f,part));
            RGB c=(i%2 ? iris : sky)*power;
            link(a,head,c*.81f,1150);
            flare(a,c,3.4f);
            flare(head,c,5.0f);
        }
    }
    for (RGB c : buffer) {
        float density=std::max({c.r,c.g,c.b});
        float scale=envelope/(1+.0042f*std::max(0.f,density-251.f));
        *pixels++=uint8_t(255.5f-std::min(255.f,c.r*scale));
        *pixels++=uint8_t(255.5f-std::min(255.f,c.g*scale));
        *pixels++=uint8_t(255.5f-std::min(255.f,c.b*scale));
    }
}
