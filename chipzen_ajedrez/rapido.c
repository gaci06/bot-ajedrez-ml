/* Búsqueda rápida para Chipzen: la misma red que bot.py, con la búsqueda en C.
 *
 * Qué añade a la búsqueda de bot.py (negamax, alfa-beta, capturas al final, extensión de jaque):
 *   - acumulador: al mover una pieza solo se recalcula lo que cambia en la primera capa de la red
 *   - tabla de transposición: no repite posiciones ya miradas
 *   - PVS, jugadas asesinas e historial: mira antes lo prometedor y poda más
 *   - jugada nula, poda por margen y reducciones: dedica menos a lo que parece malo
 * El reparto del tiempo es el de reloj.py. Lo usa rapido.py con ctypes.
 *
 *   gcc -O3 -shared -fPIC -o librapido.so rapido.c -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint64_t U;
enum { P, N, B, R, Q, K };
#define MATE 30000
#define INF 32000
#define MAXPLY 96
#define ESCALA 270.0f /* puntos por unidad de logit: 100 es más o menos un peón */
#define OCULTA 256
#define SEG 32
#define BIT(s) (1ULL << (s))
#define LSB(b) __builtin_ctzll(b)
#define MSB(b) (63 - __builtin_clzll(b))
#define CUENTA(b) __builtin_popcountll(b)
#if defined(__x86_64__) && defined(__linux__)
#define MULTI __attribute__((target_clones("arch=haswell", "default")))
#else
#define MULTI
#endif

typedef struct {
    U bb[12], occ[2], clave;
    int8_t c[64]; /* pieza de cada casilla, -1 vacía; 0-5 blancas PNBRQK, 6-11 negras */
    int turno, enroque, ep, medio; /* turno 0 blancas; enroque KQkq = 1 2 4 8 */
} Pos;

/* ---------- Red ----------
 * Con enteros de 16 bits: caben el doble de números por instrucción que con float. Cada peso se guarda
 * multiplicado por EA o EB y redondeado. En la segunda capa solo cuentan las neuronas activas, de dos en
 * dos, que es como multiplica la instrucción madd. */
#define EA 512.0f
#define EB 2048.0f
typedef int16_t Acc;
static int16_t W0[773][OCULTA] __attribute__((aligned(32))), b0[OCULTA] __attribute__((aligned(32)));
static int16_t W1[OCULTA + 1][SEG] __attribute__((aligned(32))); /* la fila extra, a cero, completa la última pareja */
static int32_t b1[SEG] __attribute__((aligned(32)));
static float W2[SEG] __attribute__((aligned(32))), b2;
static Acc acc[MAXPLY + 8][OCULTA] __attribute__((aligned(32)));

MULTI static void sumar(Acc *d, const Acc *o, const int *mas, int nm, const int *menos, int nn) {
    int16_t t[OCULTA] __attribute__((aligned(32)));
    memcpy(t, o, sizeof t);
    for (int k = 0; k < nm; k++) { const int16_t *w = W0[mas[k]]; for (int i = 0; i < OCULTA; i++) t[i] += w[i]; }
    for (int k = 0; k < nn; k++) { const int16_t *w = W0[menos[k]]; for (int i = 0; i < OCULTA; i++) t[i] -= w[i]; }
    memcpy(d, t, sizeof t);
}

static int activas(const Acc *a, int *l) {
    int n = 0;
    for (int i = 0; i < OCULTA; i++) { l[n] = i; n += a[i] > 0; }
    return n;
}

static float final(const int32_t *h) {
    float s = 0;
    for (int j = 0; j < SEG; j++) s += (h[j] > 0 ? h[j] : 0) * W2[j];
    return b2 + s / (EA * EB);
}

static float salida_general(const Acc *a) { /* logit de que ganen blancas */
    int l[OCULTA + 1], n = activas(a, l);
    int32_t h[SEG];
    memcpy(h, b1, sizeof h);
    for (int k = 0; k < n; k++) for (int j = 0; j < SEG; j++) h[j] += a[l[k]] * W1[l[k]][j];
    return final(h);
}

#if defined(__x86_64__)
#include <immintrin.h>
__attribute__((target("avx2,fma"))) static float salida_avx2(const Acc *a) {
    int l[OCULTA + 2], n = 0;
    for (int i = 0; i < OCULTA; i += 16) {
        __m256i c = _mm256_cmpgt_epi16(_mm256_load_si256((const __m256i *)(a + i)), _mm256_setzero_si256());
        unsigned m = _mm256_movemask_epi8(_mm256_packs_epi16(c, _mm256_setzero_si256()));
        for (m = (m & 0xff) | (m >> 8 & 0xff00); m; m &= m - 1) l[n++] = i + __builtin_ctz(m);
    }
    if (n & 1) l[n++] = OCULTA;
    __m256 s = _mm256_setzero_ps();
    for (int j = 0; j < SEG; j += 32) { /* 32 salidas a la vez, sin salir de los registros */
        __m256i x0 = _mm256_setzero_si256(), x1 = x0, x2 = x0, x3 = x0;
        for (int k = 0; k < n; k += 2) {
            const int16_t *u = W1[l[k]] + j, *v = W1[l[k + 1]] + j;
            uint32_t par = (uint16_t)a[l[k]] | (uint32_t)(uint16_t)(l[k + 1] < OCULTA ? a[l[k + 1]] : 0) << 16;
            __m256i q = _mm256_set1_epi32((int)par), u0 = _mm256_load_si256((const __m256i *)u), v0 = _mm256_load_si256((const __m256i *)v),
                    u1 = _mm256_load_si256((const __m256i *)(u + 16)), v1 = _mm256_load_si256((const __m256i *)(v + 16));
            x0 = _mm256_add_epi32(x0, _mm256_madd_epi16(q, _mm256_unpacklo_epi16(u0, v0)));
            x1 = _mm256_add_epi32(x1, _mm256_madd_epi16(q, _mm256_unpackhi_epi16(u0, v0)));
            x2 = _mm256_add_epi32(x2, _mm256_madd_epi16(q, _mm256_unpacklo_epi16(u1, v1)));
            x3 = _mm256_add_epi32(x3, _mm256_madd_epi16(q, _mm256_unpackhi_epi16(u1, v1)));
        }
        __m256i h[4] = {_mm256_permute2x128_si256(x0, x1, 0x20), _mm256_permute2x128_si256(x0, x1, 0x31), /* deshacer el orden de unpack */
                        _mm256_permute2x128_si256(x2, x3, 0x20), _mm256_permute2x128_si256(x2, x3, 0x31)};
        for (int k = 0; k < 4; k++) {
            __m256i t = _mm256_max_epi32(_mm256_add_epi32(h[k], _mm256_load_si256((const __m256i *)(b1 + j + 8 * k))), _mm256_setzero_si256());
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(t), _mm256_load_ps(W2 + j + 8 * k), s);
        }
    }
    float r[8];
    _mm256_storeu_ps(r, s);
    return b2 + (r[0] + r[1] + r[2] + r[3] + r[4] + r[5] + r[6] + r[7]) / (EA * EB);
}
static int hay_avx2;
static inline float salida(const Acc *a) { return hay_avx2 ? salida_avx2(a) : salida_general(a); }
#else
static inline float salida(const Acc *a) { return salida_general(a); }
#endif

static int cuantizar(int16_t *d, const float *o, int n, float e) { /* devuelve cuántos no caben */
    int mal = 0;
    for (int i = 0; i < n; i++) { float x = roundf(o[i] * e); if (fabsf(x) > 32767) mal++; d[i] = (int16_t)x; }
    return mal;
}

/* ---------- Tablas de ataques ---------- */
static U at_n[64], at_k[64], at_p[2][64], rayo[8][64], z_pieza[12][64], z_enr[16], z_ep[8], z_turno;
static int red_lmr[64][64];
static const int DF[8] = {0, 1, 1, 1, 0, -1, -1, -1}, DR[8] = {1, 1, 0, -1, -1, -1, 0, 1}; /* N NE E SE S SO O NO */

static U azar(void) {
    static U s = 0x9E3779B97F4A7C15ULL;
    U z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void tablas(void) {
    static const int nf[8] = {1, 2, 2, 1, -1, -2, -2, -1}, nr[8] = {2, 1, -1, -2, -2, -1, 1, 2};
    for (int s = 0; s < 64; s++) {
        int f = s & 7, r = s >> 3;
        for (int d = 0; d < 8; d++) {
            int a = f + nf[d], b = r + nr[d];
            if (a >= 0 && a < 8 && b >= 0 && b < 8) at_n[s] |= BIT(b * 8 + a);
            a = f + DF[d], b = r + DR[d];
            if (a >= 0 && a < 8 && b >= 0 && b < 8) at_k[s] |= BIT(b * 8 + a);
            for (; a >= 0 && a < 8 && b >= 0 && b < 8; a += DF[d], b += DR[d]) rayo[d][s] |= BIT(b * 8 + a);
        }
        if (r < 7) { if (f) at_p[0][s] |= BIT(s + 7); if (f < 7) at_p[0][s] |= BIT(s + 9); }
        if (r > 0) { if (f) at_p[1][s] |= BIT(s - 9); if (f < 7) at_p[1][s] |= BIT(s - 7); }
        for (int p = 0; p < 12; p++) z_pieza[p][s] = azar();
    }
    for (int i = 0; i < 16; i++) z_enr[i] = azar();
    for (int i = 0; i < 8; i++) z_ep[i] = azar();
    z_turno = azar();
    for (int d = 1; d < 64; d++) for (int n = 1; n < 64; n++) red_lmr[d][n] = (int)(0.5 + log(d) * log(n) / 2.1);
}

static inline U rayo_de(int d, int s, U occ) {
    U a = rayo[d][s], b = a & occ;
    if (!b) return a;
    int p = (d <= 2 || d == 7) ? LSB(b) : MSB(b); /* N, NE, E y NO suben de casilla */
    return a ^ rayo[d][p];
}
static inline U at_b(int s, U o) { return rayo_de(1, s, o) | rayo_de(3, s, o) | rayo_de(5, s, o) | rayo_de(7, s, o); }
static inline U at_r(int s, U o) { return rayo_de(0, s, o) | rayo_de(2, s, o) | rayo_de(4, s, o) | rayo_de(6, s, o); }

static U atacantes(const Pos *p, int s, U occ) {
    return (at_p[1][s] & p->bb[P]) | (at_p[0][s] & p->bb[6 + P]) | (at_n[s] & (p->bb[N] | p->bb[6 + N])) |
           (at_k[s] & (p->bb[K] | p->bb[6 + K])) |
           (at_b(s, occ) & (p->bb[B] | p->bb[6 + B] | p->bb[Q] | p->bb[6 + Q])) |
           (at_r(s, occ) & (p->bb[R] | p->bb[6 + R] | p->bb[Q] | p->bb[6 + Q]));
}
static inline int atacada(const Pos *p, int s, int por) { return (atacantes(p, s, p->occ[0] | p->occ[1]) & p->occ[por]) != 0; }
static inline int en_jaque(const Pos *p, int color) { return atacada(p, LSB(p->bb[6 * color + K]), !color); }

/* ---------- Jugadas: origen | destino << 6 | promoción << 12 ---------- */
#define DE(m) ((m) & 63)
#define A(m) (((m) >> 6) & 63)
#define PROM(m) ((m) >> 12)

static int generar(const Pos *p, int *l, int solo_capturas) {
    int n = 0, t = p->turno, o = 6 * t;
    U mias = p->occ[t], suyas = p->occ[!t], occ = mias | suyas, dest = solo_capturas ? suyas : ~mias;
    for (U b = p->bb[o + P]; b; b &= b - 1) {
        int s = LSB(b), ade = t ? s - 8 : s + 8, ult = t ? (s >> 3) == 1 : (s >> 3) == 6;
        U d = at_p[t][s] & (suyas | (p->ep >= 0 ? BIT(p->ep) : 0));
        if (!(occ & BIT(ade)) && (!solo_capturas || ult)) {
            d |= BIT(ade);
            if ((s >> 3) == (t ? 6 : 1) && !solo_capturas) { int a2 = t ? s - 16 : s + 16; if (!(occ & BIT(a2))) d |= BIT(a2); }
        }
        for (; d; d &= d - 1) {
            int m = s | LSB(d) << 6;
            if (ult) { l[n++] = m | Q << 12; if (!solo_capturas) { l[n++] = m | R << 12; l[n++] = m | B << 12; l[n++] = m | N << 12; } }
            else l[n++] = m;
        }
    }
    for (int k = N; k <= K; k++)
        for (U b = p->bb[o + k]; b; b &= b - 1) {
            int s = LSB(b);
            U d = k == N ? at_n[s] : k == B ? at_b(s, occ) : k == R ? at_r(s, occ) : k == Q ? at_b(s, occ) | at_r(s, occ) : at_k[s];
            for (d &= dest; d; d &= d - 1) l[n++] = s | LSB(d) << 6;
        }
    if (!solo_capturas) {
        int e = t ? 60 : 4, c = t ? p->enroque >> 2 : p->enroque;
        if ((c & 1) && !(occ & (BIT(e + 1) | BIT(e + 2))) && !atacada(p, e, !t) && !atacada(p, e + 1, !t)) l[n++] = e | (e + 2) << 6;
        if ((c & 2) && !(occ & (BIT(e - 1) | BIT(e - 2) | BIT(e - 3))) && !atacada(p, e, !t) && !atacada(p, e - 1, !t)) l[n++] = e | (e - 2) << 6;
    }
    return n;
}

static inline void quitar(Pos *p, int x, int s) { p->bb[x] ^= BIT(s); p->occ[x / 6] ^= BIT(s); p->c[s] = -1; p->clave ^= z_pieza[x][s]; }
static inline void poner(Pos *p, int x, int s) { p->bb[x] ^= BIT(s); p->occ[x / 6] ^= BIT(s); p->c[s] = x; p->clave ^= z_pieza[x][s]; }

static int pierde_enroque(int s) { return s == 4 ? 3 : s == 60 ? 12 : s == 7 ? 1 : s == 0 ? 2 : s == 63 ? 4 : s == 56 ? 8 : 0; }

/* Hace la jugada en q. Devuelve 0 si deja el rey en jaque. Si a no es NULL, actualiza el acumulador. */
static int jugar(const Pos *p, Pos *q, int m, const Acc *a, Acc *b) {
    int de = DE(m), a_ = A(m), pr = PROM(m), t = p->turno, x = p->c[de], cap = p->c[a_], mas[6], nm = 0, menos[8], nn = 0;
    *q = *p;
    if (p->ep >= 0) q->clave ^= z_ep[p->ep & 7];
    q->ep = -1;
    q->medio++;
    if (cap >= 0) { quitar(q, cap, a_); menos[nn++] = cap * 64 + a_; q->medio = 0; }
    quitar(q, x, de); menos[nn++] = x * 64 + de;
    int y = pr ? 6 * t + pr : x;
    poner(q, y, a_); mas[nm++] = y * 64 + a_;
    if (x % 6 == P) {
        q->medio = 0;
        if (a_ == p->ep && p->ep >= 0) { int s = t ? a_ + 8 : a_ - 8, v = 6 * !t + P; quitar(q, v, s); menos[nn++] = v * 64 + s; }
        if (abs(a_ - de) == 16) {
            int e = (a_ + de) / 2;
            if (at_p[t][e] & p->bb[6 * !t + P]) { q->ep = e; q->clave ^= z_ep[e & 7]; } /* solo si se puede capturar */
        }
    } else if (x % 6 == K && abs(a_ - de) == 2) {
        int td = a_ > de ? a_ + 1 : a_ - 2, ta = a_ > de ? a_ - 1 : a_ + 1, v = 6 * t + R;
        quitar(q, v, td); poner(q, v, ta); menos[nn++] = v * 64 + td; mas[nm++] = v * 64 + ta;
    }
    if (en_jaque(q, t)) return 0;
    int e2 = p->enroque & ~(pierde_enroque(de) | pierde_enroque(a_));
    if (e2 != p->enroque) {
        q->clave ^= z_enr[p->enroque] ^ z_enr[e2];
        for (int i = 0; i < 4; i++) if ((p->enroque ^ e2) >> i & 1) menos[nn++] = 769 + i;
        q->enroque = e2;
    }
    q->turno = !t; q->clave ^= z_turno;
    if (t) mas[nm++] = 768; else menos[nn++] = 768;
    if (a) sumar(b, a, mas, nm, menos, nn);
    return 1;
}

static void leer_fen(Pos *p, const char *f) {
    memset(p, 0, sizeof *p); memset(p->c, -1, 64);
    int r = 7, c = 0;
    for (; *f && *f != ' '; f++) {
        if (*f == '/') { r--; c = 0; } else if (*f >= '1' && *f <= '8') c += *f - '0';
        else { const char *l = "PNBRQKpnbrqk"; poner(p, (int)(strchr(l, *f) - l), r * 8 + c++); }
    }
    f++; p->turno = *f == 'b'; f += 2;
    for (; *f && *f != ' '; f++) { const char *l = "KQkq", *q = strchr(l, *f); if (q) p->enroque |= 1 << (q - l); }
    p->ep = -1;
    if (*f) f++;
    if (*f && *f != '-') { int e = f[0] - 'a' + 8 * (f[1] - '1'); if (at_p[!p->turno][e] & p->bb[6 * p->turno + P]) p->ep = e; f += 2; } else if (*f) f++;
    p->medio = *f ? atoi(f) : 0;
    /* derechos de enroque sin rey o torre en su sitio no cuentan */
    if (p->c[4] != K) p->enroque &= ~3;
    if (p->c[60] != 6 + K) p->enroque &= ~12;
    if (p->c[7] != R) p->enroque &= ~1;
    if (p->c[0] != R) p->enroque &= ~2;
    if (p->c[63] != 6 + R) p->enroque &= ~4;
    if (p->c[56] != 6 + R) p->enroque &= ~8;
    p->clave ^= z_enr[p->enroque] ^ (p->turno ? z_turno : 0) ^ (p->ep >= 0 ? z_ep[p->ep & 7] : 0);
}

static void acumular(const Pos *p, Acc *a) {
    int l[40], n = 0;
    for (int s = 0; s < 64; s++) if (p->c[s] >= 0) l[n++] = p->c[s] * 64 + s;
    if (!p->turno) l[n++] = 768;
    for (int i = 0; i < 4; i++) if (p->enroque >> i & 1) l[n++] = 769 + i;
    memcpy(a, b0, sizeof b0);
    sumar(a, a, l, n, NULL, 0);
}

/* ---------- Evaluación: la de puntuar() en bot.py, en puntos y desde quien mueve ---------- */
static float a_puntos(float s) { if (s > .9999f) s = .9999f; if (s < -.9999f) s = -.9999f; return ESCALA * logf((1 + s) / (1 - s)); }
static float a_valor(float cp) { return 2 / (1 + expf(-cp / ESCALA)) - 1; }

static int rey_solo(const Pos *p, float *v) { /* 0 nada, 1 mate elemental (v desde blancas), 2 solo peones */
    int sb = CUENTA(p->occ[0]) == 1, sn = CUENTA(p->occ[1]) == 1;
    if (sb == sn) return 0;
    int f = sb, o = 6 * f, mayores = CUENTA(p->bb[o + Q] | p->bb[o + R]), menores = CUENTA(p->bb[o + B] | p->bb[o + N]);
    if (!mayores && menores < 2) return 2;
    int mat = CUENTA(p->bb[o]) + 3 * menores + 5 * CUENTA(p->bb[o + R]) + 9 * CUENTA(p->bb[o + Q]);
    int rf = LSB(p->bb[o + K]), rs = LSB(p->bb[6 * !f + K]), r = rs >> 3, c = rs & 7;
    int lejos = (3 - r > r - 4 ? 3 - r : r - 4) + (3 - c > c - 4 ? 3 - c : c - 4), dist = abs((rf >> 3) - r) + abs((rf & 7) - c);
    float x = .92f + .0005f * (mat < 39 ? mat : 39) + .04f * lejos / 6 + .02f * (14 - dist) / 14;
    *v = f ? -x : x;
    return 1;
}

static int evaluar(const Pos *p, const Acc *a) {
    float v, cp;
    int r = rey_solo(p, &v);
    if (r == 1) cp = a_puntos(v);
    else { cp = ESCALA * salida(a); if (r == 2) cp = a_puntos(.9f * a_valor(cp)); }
    if (cp > 5000) cp = 5000;
    if (cp < -5000) cp = -5000;
    return (int)(p->turno ? -cp : cp);
}

/* ---------- Búsqueda ---------- */
typedef struct { U clave; int16_t valor, eval; uint16_t jugada; int8_t prof; uint8_t tipo; } Tt; /* 1 exacto, 2 mínimo, 3 máximo */
#define TT_N (1 << 21)
static Tt *tt;
static U claves[1400];
static int n_claves, raiz_claves, parar, asesinas[MAXPLY + 8][2], hist[2][64][64];
static long nodos;
static double limite, maximo, inicio_prof, coste_ant, factor;
static int uso_banco, dudosa;
static const int VAL[6] = {100, 300, 320, 500, 900, 10000};

static double ahora(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
static int merece_banco(void) { return dudosa || inicio_prof + factor * coste_ant <= maximo; }
static void reloj(void) {
    if ((nodos & 1023) || ahora() <= limite) return;
    if (limite < maximo && merece_banco()) { limite = maximo; uso_banco = 1; } else parar = 1;
}

static int tablas_por_posicion(const Pos *p) {
    if (p->medio >= 100) return 1;
    int veces = 0;
    for (int k = 4; k <= p->medio && n_claves - 1 - k >= 0; k += 2) { /* claves[n_claves - 1] es la actual */
        int i = n_claves - 1 - k;
        if (claves[i] == p->clave && (i >= raiz_claves || ++veces == 2)) return 1;
    }
    if (!(p->bb[P] | p->bb[6 + P] | p->bb[R] | p->bb[6 + R] | p->bb[Q] | p->bb[6 + Q])) {
        U n = p->bb[N] | p->bb[6 + N], b = p->bb[B] | p->bb[6 + B];
        const U claras = 0x55AA55AA55AA55AAULL;
        if (CUENTA(n | b) <= 1 || (!n && (!(b & claras) || !(b & ~claras)))) return 1;
    }
    return 0;
}

/* ¿Gana material el cambio en la casilla de destino? */
static int see(const Pos *p, int m) {
    int a_ = A(m), de = DE(m), g[32], d = 0, t = p->turno, x = p->c[de] % 6;
    U occ = p->occ[0] | p->occ[1], at;
    g[0] = p->c[a_] >= 0 ? VAL[p->c[a_] % 6] : (x == P && (a_ & 7) != (de & 7)) ? VAL[P] : 0;
    if (PROM(m)) { g[0] += VAL[PROM(m)] - VAL[P]; x = PROM(m); }
    occ ^= BIT(de);
    for (t = !t;; t = !t) {
        at = atacantes(p, a_, occ) & occ & p->occ[t];
        if (!at || d >= 30) break;
        int k = P;
        while (!(at & p->bb[6 * t + k])) k++;
        d++;
        g[d] = VAL[x] - g[d - 1];
        if (k == K && (atacantes(p, a_, occ ^ BIT(LSB(at & p->bb[6 * t + K]))) & occ & p->occ[!t])) { d--; break; }
        occ ^= BIT(LSB(at & p->bb[6 * t + k]));
        x = k;
    }
    while (d) { if (-g[d] < g[d - 1]) g[d - 1] = -g[d]; d--; }
    return g[0];
}

static inline int es_captura(const Pos *p, int m) { return p->c[A(m)] >= 0 || (p->c[DE(m)] % 6 == P && (DE(m) & 7) != (A(m) & 7)); }

static void puntuar_jugadas(const Pos *p, const int *l, int *s, int n, int tj, int ply) {
    for (int i = 0; i < n; i++) {
        int m = l[i];
        if (m == tj) s[i] = 1 << 30;
        else if (es_captura(p, m) || PROM(m) == Q) {
            int v = p->c[A(m)] >= 0 ? VAL[p->c[A(m)] % 6] : 100;
            s[i] = (see(p, m) >= 0 ? 1 << 26 : -(1 << 26)) + 16 * v - p->c[DE(m)] % 6 + (PROM(m) ? 9000 : 0);
        } else if (PROM(m)) s[i] = -(1 << 27);
        else if (m == asesinas[ply][0]) s[i] = 1 << 25;
        else if (m == asesinas[ply][1]) s[i] = (1 << 25) - 1;
        else s[i] = hist[p->turno][DE(m)][A(m)];
    }
}
static int siguiente(int *l, int *s, int n, int i) {
    int k = i;
    for (int j = i + 1; j < n; j++) if (s[j] > s[k]) k = j;
    int m = l[k], v = s[k]; l[k] = l[i]; s[k] = s[i]; l[i] = m; s[i] = v;
    return m;
}

static int capturas(const Pos *p, int alfa, int beta, int ply) {
    nodos++; reloj();
    if (parar) return 0;
    if (tablas_por_posicion(p)) return 0;
    int jaque = en_jaque(p, p->turno), mejor = -INF, quieto = 0;
    if (ply >= MAXPLY - 1) return evaluar(p, acc[ply]);
    if (!jaque) {
        Tt *e = &tt[p->clave & (TT_N - 1)];
        quieto = e->clave == p->clave && e->eval != INF ? e->eval : evaluar(p, acc[ply]);
        if (quieto >= beta) return quieto;
        if (quieto > alfa) alfa = quieto;
        mejor = quieto;
    }
    int l[256], s[256], n = generar(p, l, !jaque), legales = 0;
    puntuar_jugadas(p, l, s, n, 0, ply);
    for (int i = 0; i < n; i++) {
        int m = siguiente(l, s, n, i);
        if (!jaque) {
            if (s[i] < 0) break; /* cambios que pierden material */
            int v = (p->c[A(m)] >= 0 ? VAL[p->c[A(m)] % 6] : 100) + (PROM(m) ? 800 : 0);
            if (quieto + v + 250 <= alfa) continue;
        }
        Pos q;
        if (!jugar(p, &q, m, acc[ply], acc[ply + 1])) continue;
        legales++;
        claves[n_claves++] = q.clave;
        int v = -capturas(&q, -beta, -alfa, ply + 1);
        n_claves--;
        if (parar) return 0;
        if (v > mejor) { mejor = v; if (v > alfa) alfa = v; if (v >= beta) break; }
    }
    if (jaque && !legales) return -MATE + ply;
    return mejor;
}

static int raiz_mejor, raiz_valor;

static int buscar(const Pos *p, int prof, int alfa, int beta, int ply, int nula) {
    if (ply && tablas_por_posicion(p)) {
        if (p->medio < 100 || !en_jaque(p, p->turno)) return 0;
    }
    int jaque = en_jaque(p, p->turno);
    if (jaque) prof++;
    if (prof <= 0) return capturas(p, alfa, beta, ply);
    nodos++; reloj();
    if (parar) return 0;
    if (ply >= MAXPLY - 1) return evaluar(p, acc[ply]);
    int pv = beta - alfa > 1, alfa0 = alfa;
    Tt *e = &tt[p->clave & (TT_N - 1)];
    int hay = e->clave == p->clave, tj = hay ? e->jugada : 0, ev;
    if (hay && ply && !pv && e->prof >= prof) {
        int v = e->valor;
        if (v > MATE - 200) v -= ply; else if (v < -MATE + 200) v += ply;
        if (e->tipo == 1 || (e->tipo == 2 && v >= beta) || (e->tipo == 3 && v <= alfa)) return v;
    }
    ev = jaque ? INF : hay && e->eval != INF ? e->eval : evaluar(p, acc[ply]);
    if (!pv && !jaque && abs(beta) < MATE - 200) {
        if (prof <= 3 && ev - 130 * prof >= beta) return ev;
        int o = 6 * p->turno;
        if (nula && prof >= 3 && ev >= beta && (p->bb[o + N] | p->bb[o + B] | p->bb[o + R] | p->bb[o + Q])) {
            Pos q = *p;
            if (p->ep >= 0) { q.clave ^= z_ep[p->ep & 7]; q.ep = -1; }
            q.turno = !p->turno; q.clave ^= z_turno; q.medio = 0;
            int x = 768;
            if (p->turno) sumar(acc[ply + 1], acc[ply], &x, 1, NULL, 0); else sumar(acc[ply + 1], acc[ply], NULL, 0, &x, 1);
            claves[n_claves++] = q.clave;
            int v = -buscar(&q, prof - 3 - prof / 4, -beta, -beta + 1, ply + 1, 0);
            n_claves--;
            if (parar) return 0;
            if (v >= beta) return v > MATE - 200 ? beta : v;
        }
    }
    int l[256], s[256], n = generar(p, l, 0), legales = 0, mejor = -INF, mj = 0, quietas[256], nq = 0;
    if (!ply && raiz_mejor) tj = raiz_mejor;
    puntuar_jugadas(p, l, s, n, tj, ply);
    for (int i = 0; i < n; i++) {
        int m = siguiente(l, s, n, i), tranquila = !es_captura(p, m) && !PROM(m), v;
        if (!pv && !jaque && tranquila && legales > 3 + prof * prof && prof <= 3 && mejor > -MATE + 200) continue;
        Pos q;
        if (!jugar(p, &q, m, acc[ply], acc[ply + 1])) continue;
        legales++;
        claves[n_claves++] = q.clave;
        if (legales == 1) v = -buscar(&q, prof - 1, -beta, -alfa, ply + 1, 1);
        else {
            int r = 0;
            if (prof >= 3 && legales > 3 && !jaque && (tranquila || s[i] < 0)) {
                r = red_lmr[prof < 63 ? prof : 63][legales < 63 ? legales : 63] - pv;
                if (r > 0 && (m == asesinas[ply][0] || en_jaque(&q, q.turno))) r--;
                if (r < 0) r = 0;
                if (r > prof - 2) r = prof - 2;
            }
            v = -buscar(&q, prof - 1 - r, -alfa - 1, -alfa, ply + 1, 1);
            if (!parar && r && v > alfa) v = -buscar(&q, prof - 1, -alfa - 1, -alfa, ply + 1, 1);
            if (!parar && v > alfa && v < beta) v = -buscar(&q, prof - 1, -beta, -alfa, ply + 1, 1);
        }
        n_claves--;
        if (parar) return 0;
        if (v > mejor) {
            mejor = v; mj = m;
            if (!ply) { raiz_mejor = m; raiz_valor = v; }
            if (v > alfa) alfa = v;
            if (alfa >= beta) {
                if (tranquila) {
                    if (asesinas[ply][0] != m) { asesinas[ply][1] = asesinas[ply][0]; asesinas[ply][0] = m; }
                    int g = prof * prof; if (g > 400) g = 400;
                    int *h = &hist[p->turno][DE(m)][A(m)]; *h += g * 32 - *h * g / 512;
                    for (int k = 0; k < nq; k++) { h = &hist[p->turno][DE(quietas[k])][A(quietas[k])]; *h -= g * 32 + *h * g / 512; }
                }
                break;
            }
        }
        if (tranquila) quietas[nq++] = m;
    }
    if (!legales) return jaque ? -MATE + ply : 0;
    int v = mejor;
    if (v > MATE - 200) v += ply; else if (v < -MATE + 200) v -= ply;
    e = &tt[p->clave & (TT_N - 1)];
    if (e->clave != p->clave || prof >= e->prof - 2) *e = (Tt){p->clave, v, ev, mj, prof > 100 ? 100 : prof, mejor >= beta ? 2 : mejor > alfa0 ? 1 : 3};
    return mejor;
}

/* ---------- Lo que llama rapido.py ---------- */
int iniciar(const float *w0, const float *B0, const float *w1, const float *B1, const float *w2, const float *B2) {
    if (!z_turno) tablas();
    int mal = cuantizar(W0[0], w0, 773 * OCULTA, EA) + cuantizar(b0, B0, OCULTA, EA) + cuantizar(W1[0], w1, OCULTA * SEG, EB);
    for (int j = 0; j < SEG; j++) b1[j] = (int32_t)roundf(B1[j] * EA * EB);
    memcpy(W2, w2, sizeof W2); b2 = *B2;
#if defined(__x86_64__)
    hay_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    if (!tt) tt = calloc(TT_N, sizeof(Tt));
    return mal;
}
void nueva_partida(void) { memset(tt, 0, sizeof(Tt) * TT_N); memset(hist, 0, sizeof hist); }

static void colocar(Pos *p, const char *fen, const uint16_t *js, int n) {
    leer_fen(p, fen);
    n_claves = 0; claves[n_claves++] = p->clave;
    for (int i = 0; i < n; i++) { Pos q; jugar(p, &q, js[i], NULL, NULL); *p = q; claves[n_claves++] = p->clave; }
}

/* sal: jugada, valor (en puntos), profundidad, nodos, profundidades extra, uso de banco. Devuelve la jugada. */
int pensar(const char *fen, const uint16_t *js, int n, double gratis_ms, double maximo_ms, int prof_max, double *fac, double *sal) {
    Pos p; colocar(&p, fen, js, n);
    raiz_claves = n_claves - 1; /* lo repetido dentro de la búsqueda cuenta como tablas */
    acumular(&p, acc[0]);
    memset(asesinas, 0, sizeof asesinas);
    for (int i = 0; i < 2 * 64 * 64; i++) (&hist[0][0][0])[i] /= 4;
    double t0 = ahora();
    parar = uso_banco = dudosa = raiz_mejor = raiz_valor = 0; nodos = 0; factor = *fac;
    limite = maximo = 1e300;
    buscar(&p, 1, -INF, INF, 0, 0);
    int mejor = raiz_mejor, valor = raiz_valor, alc = 1, extra = 0;
    limite = t0 + gratis_ms; maximo = t0 + maximo_ms; coste_ant = ahora() - t0;
    for (int d = 2; d <= prof_max; d++) {
        if (abs(valor) >= MATE - 200 && MATE - abs(valor) <= d) break;
        inicio_prof = ahora();
        if (uso_banco && !merece_banco()) break;
        raiz_mejor = mejor;
        raiz_valor = -INF;
        buscar(&p, d, -INF, INF, 0, 0);
        if (parar) { if (raiz_valor > -INF) { mejor = raiz_mejor; valor = raiz_valor; } break; }
        double c = ahora() - inicio_prof;
        if (d >= 4 && coste_ant > 5) { double f = c / coste_ant; f = f < 1.3 ? 1.3 : f > 12 ? 12 : f; factor = .7 * factor + .3 * f; }
        coste_ant = c; dudosa = raiz_mejor != mejor;
        mejor = raiz_mejor; valor = raiz_valor; alc = d; extra += uso_banco;
    }
    *fac = factor;
    sal[0] = mejor; sal[1] = valor; sal[2] = alc; sal[3] = nodos; sal[4] = extra; sal[5] = uso_banco;
    return mejor;
}

int con_avx2(void) {
#if defined(__x86_64__)
    return hay_avx2;
#else
    return 0;
#endif
}

/* Para las pruebas */
int evaluar_fen(const char *fen) { Pos p; leer_fen(&p, fen); acumular(&p, acc[0]); return evaluar(&p, acc[0]); }
int error_acumulador(const char *fen, const uint16_t *js, int n) {
    static Acc x[OCULTA] __attribute__((aligned(32))), y[OCULTA] __attribute__((aligned(32)));
    Pos p, q; leer_fen(&p, fen); acumular(&p, x);
    for (int i = 0; i < n; i++) { jugar(&p, &q, js[i], x, y); memcpy(x, y, sizeof x); p = q; }
    acumular(&p, y);
    int e = 0; for (int i = 0; i < OCULTA; i++) if (abs(x[i] - y[i]) > e) e = abs(x[i] - y[i]);
    return e;
}
float dif_avx2(const char *fen) { Pos p; leer_fen(&p, fen); acumular(&p, acc[0]); return fabsf(salida(acc[0]) - salida_general(acc[0])); }
static long contar(const Pos *p, int d) {
    int l[256], n = generar(p, l, 0); long t = 0; Pos q;
    for (int i = 0; i < n; i++) if (jugar(p, &q, l[i], NULL, NULL)) t += d > 1 ? contar(&q, d - 1) : 1;
    return t;
}
long perft(const char *fen, int d) { Pos p; leer_fen(&p, fen); return contar(&p, d); }
