// CPU test: sensorToPano and panoDepthCPU (the 360 depth picture). In a 1024 x 512 picture,
// 90 deg is 256 columns or 256 rows, and ahead and level is column 512, row 256.

#include "../generic/pano_cpu.h"   // panoDepthCPU (and geometry.h: sensorToPano, setPose, Transform)
#include <cstdio>
#include <cmath>
#include <vector>

int failures = 0;   // how many checks have failed so far

// "Close enough": a float near 1000 is only exact to about 0.0001, so allow 0.001 of a box.
bool closeTo(float a, float b) { return fabsf(a - b) < 1e-3f; }

// Print PASS or FAIL for one check, and count the failures.
void report(const char* name, bool ok) {
    printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

// Run one dot through sensorToPano and check the column, the row and the distance.
void expectPano(const char* name, float x, float y, float z, int W, int H,
                float expectedU, float expectedV, float expectedDistance) {
    float u, v, distance;
    sensorToPano(x, y, z, W, H, u, v, distance);
    bool ok = closeTo(u, expectedU) && closeTo(v, expectedV) && closeTo(distance, expectedDistance);
    report(name, ok);
    if (!ok) printf("      got column %f, row %f, distance %f\n"
                    "      expected column %f, row %f, distance %f\n",
                    u, v, distance, expectedU, expectedV, expectedDistance);
}

// ---- Helpers for panoDepthCPU (the whole 360 depth picture) ----

// Draw the dots from the given sensor into a fresh W x H picture.
std::vector<float> drawPano(const std::vector<Point>& pts, const Transform& worldToSensor, int W, int H) {
    std::vector<float> depth((size_t)W * H, 1e30f);   // every box starts "really far"
    panoDepthCPU(pts, worldToSensor, W, H, depth);
    return depth;
}

// How many boxes have a dot in them? Also hands back the position of the last one found.
int countFilled(const std::vector<float>& depth, int& lastFilled) {
    int filled = 0;
    lastFilled = -1;
    for (int k = 0; k < (int)depth.size(); k++)
        if (depth[k] < 1e29f) { filled++; lastFilled = k; }
    return filled;
}

// One dot in, exactly one box filled: check which box and what it says.
// Pass -1 for expectedCol to skip the column check (straight up and straight down).
void expectOneBox(const char* name, Point dot, const Transform& worldToSensor, int W, int H,
                  int expectedCol, int expectedRow, float expectedDistance) {
    std::vector<float> depth = drawPano({dot}, worldToSensor, W, H);
    int at;
    int filled = countFilled(depth, at);
    int col = at % W, row = at / W;
    bool ok = filled == 1
           && (expectedCol < 0 || col == expectedCol)
           && row == expectedRow
           && closeTo(depth[at], expectedDistance);
    report(name, ok);
    if (!ok) {
        if (filled == 1) printf("      got column %d, row %d, distance %f\n", col, row, depth[at]);
        else             printf("      got %d boxes filled, expected exactly 1\n", filled);
        printf("      expected column %d, row %d, distance %f\n", expectedCol, expectedRow, expectedDistance);
    }
}

int main()
{
    const int W = 1024, H = 512;

    // ---- Straight along one direction: the answers you can see without any math ----
    //                                        x      y      z            column  row   distance
    expectPano(" 1. straight ahead",         0.0f,  0.0f,  8.0f, W, H,  512.0f, 256.0f, 8.0f);
    expectPano(" 2. directly right",         5.0f,  0.0f,  0.0f, W, H,  768.0f, 256.0f, 5.0f);
    expectPano(" 3. directly left",         -3.0f,  0.0f,  0.0f, W, H,  256.0f, 256.0f, 3.0f);

    // ---- Diagonals on the ground: 45 degrees is 128 columns ----
    // 4 across and 4 ahead: the distance is the root of 16 + 16 = 32.
    expectPano(" 4. ahead and right",        4.0f,  0.0f,  4.0f, W, H,  640.0f, 256.0f, 5.656854f);
    expectPano(" 5. ahead and left",        -2.0f,  0.0f,  2.0f, W, H,  384.0f, 256.0f, 2.828427f);
    // Behind you. Plain atan (dividing first) gets these two wrong; atan2f gets them right.
    expectPano(" 6. behind and left",       -1.0f,  0.0f, -1.0f, W, H,  128.0f, 256.0f, 1.414214f);
    expectPano(" 7. behind and right",       1.0f,  0.0f, -1.0f, W, H,  896.0f, 256.0f, 1.414214f);

    // ---- Tilted. y points DOWN, so a positive y is below you: 45 degrees is 128 rows ----
    expectPano(" 8. ahead and below",        0.0f,  4.0f,  4.0f, W, H,  512.0f, 384.0f, 5.656854f);
    // The bird on the pole: 6 right, 8 ahead (10 along the ground), 10 up.
    // The turn is atan2f(6, 8) = 36.8699 degrees = 104.8744 columns right of the middle.
    expectPano(" 9. ahead, right and above", 6.0f, -10.0f, 8.0f, W, H,  616.8744f, 128.0f, 14.142136f);
    // 3 right, 4 ahead (5 along the ground), 5 down. Same turn as case 9, tilted the other way.
    expectPano("10. ahead, right and below", 3.0f,  5.0f,  4.0f, W, H,  616.8744f, 384.0f, 7.071068f);

    // ---- A different picture size: the function must use W and H, not fixed numbers ----
    // 360 by 180 is one column and one row per degree.
    expectPano("11. directly right, 360 by 180", 5.0f, 0.0f, 0.0f, 360, 180, 270.0f, 90.0f, 5.0f);

    // ---- The edges of the picture ----
    float u, v, distance;

    // Straight up and straight down. The column is not checked: when you look
    // straight up, every turn points the same way, so any column is as good as another.
    sensorToPano(0.0f, -3.0f, 0.0f, W, H, u, v, distance);
    report("12. straight up is the top row", closeTo(v, 0.0f) && closeTo(distance, 3.0f));
    sensorToPano(0.0f, 2.0f, 0.0f, W, H, u, v, distance);
    report("13. straight down is the bottom edge", closeTo(v, 512.0f) && closeTo(distance, 2.0f));

    // Directly behind. This is where the picture wraps: the left edge (column 0)
    // and the right edge (column 1024) are the same direction, so either is right.
    sensorToPano(0.0f, 0.0f, -5.0f, W, H, u, v, distance);
    report("14. directly behind is the wrap edge",
           (closeTo(u, 0.0f) || closeTo(u, 1024.0f)) && closeTo(v, 256.0f) && closeTo(distance, 5.0f));

    // ==== panoDepthCPU: draw one or two dots, check which boxes got filled.
    // One box is 360/1024 = 0.3516 deg, so boxes = degrees * 2.8444 (whole-number part).

    // The sensor stands in the middle of the floor, not turned.
    Transform sensor;   // world -> sensor
    setPose(sensor, 0.0f, 0.0f, 15.0f, 0.0f, 0.0f);

    // 15. No dots at all: every box must still say "really far".
    {
        int at;
        report("15. no dots: no box is filled", countFilled(drawPano({}, sensor, W, H), at) == 0);
    }

    // 16. World (4, 1.5, 21) is (4, 1.5, 6) from the sensor: right, below, ahead.
    //     Turn 33.690 deg -> u = 607.83, tilt 11.751 deg -> v = 289.42.
    expectOneBox("16. ahead, right and below", {4.0f, 1.5f, 21.0f}, sensor, W, H,  607, 289, 7.365460f);

    // 17. (1, -0.5, -7) from the sensor: BEHIND, which the 360 picture must keep.
    //     Turn 171.870 deg -> u = 1000.87, tilt -4.045 deg -> v = 244.50.
    expectOneBox("17. behind, right and above", {1.0f, -0.5f, 8.0f}, sensor, W, H,  1000, 244, 7.088723f);

    // 18. Straight down: v = 512 exactly, and there is no row 512, so it goes in row 511.
    //     The column is not checked.
    expectOneBox("18. straight down goes in the last row", {0.0f, 1.5f, 15.0f}, sensor, W, H,  -1, 511, 1.5f);

    // 19. Straight up: v = 0, the top row.
    expectOneBox("19. straight up goes in the top row", {0.0f, -4.0f, 15.0f}, sensor, W, H,  -1, 0, 4.0f);

    // 20. Two dots in the same direction, 3 m and 10 m ahead: one box, and it says 3.
    //     Tried in both orders, because the answer must not depend on which dot comes first.
    {
        int at;
        std::vector<float> nearFirst = drawPano({{0.0f, 0.0f, 18.0f}, {0.0f, 0.0f, 25.0f}}, sensor, W, H);
        bool ok = countFilled(nearFirst, at) == 1 && closeTo(nearFirst[at], 3.0f);
        std::vector<float> farFirst  = drawPano({{0.0f, 0.0f, 25.0f}, {0.0f, 0.0f, 18.0f}}, sensor, W, H);
        ok = ok && countFilled(farFirst, at) == 1 && closeTo(farFirst[at], 3.0f);
        report("20. two dots in one direction: the nearer one wins, in either order", ok);
    }

    // 21. Turned right 90 deg: world (5, 1, -1) is (1, 1, 5) from the sensor.
    //     Turn 11.310 deg -> u = 544.17, tilt 11.096 deg -> v = 287.56.
    Transform turned;   // world -> sensor
    setPose(turned, 0.0f, 0.0f, 0.0f, 3.14159265f / 2.0f, 0.0f);
    expectOneBox("21. turned sensor: R is used, not just the position", {5.0f, 1.0f, -1.0f}, turned, W, H,  544, 287, 5.196152f);

    // 22. A different picture size, 360 by 180 (one box per degree), same dot as case 16:
    //     u = 180 + 33.690 = 213.69, v = 90 + 11.751 = 101.75.
    expectOneBox("22. 360 by 180 picture", {4.0f, 1.5f, 21.0f}, sensor, 360, 180,  213, 101, 7.365460f);

    // 23. Nearer than 0.1 m is skipped: a dot on the sensor has no direction,
    //     and at distance 0 it would win its box forever.
    {
        int at;
        report("23. a dot exactly on the sensor is skipped",
               countFilled(drawPano({{0.0f, 0.0f, 15.0f}}, sensor, W, H), at) == 0);
        report("23. a dot 0.05 m away is skipped",
               countFilled(drawPano({{0.0f, 0.0f, 15.05f}}, sensor, W, H), at) == 0);
        std::vector<float> kept = drawPano({{0.0f, 0.0f, 15.2f}}, sensor, W, H);
        report("23. a dot 0.2 m away is kept",
               countFilled(kept, at) == 1 && closeTo(kept[at], 0.2f));
    }

    printf("\n%d check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;   // non-zero makes run.sh stop and show the failure
}
