#ifndef POINTWALK_SIM_IDM_H
#define POINTWALK_SIM_IDM_H

// How one car following its path speeds up and slows down for the object ahead of it.

#include <cmath>

// ===== Settings =====

struct IdmSettings {
  float desiredSpeed;   // m/s on a free road
  float timeGap;        // seconds kept to the leader
  float minGap;         // metres kept to a standing leader
  float maxAccel;       // m/s^2, speeding up
  float comfortBrake;   // m/s^2, positive
};

// ===== Acceleration =====
inline float idmAcceleration(float speed, float gap, float leaderSpeed, const IdmSettings& p) {
  float extraRoom = speed * p.timeGap + speed * (speed - leaderSpeed) / (2.0f * sqrtf(p.maxAccel * p.comfortBrake));
  if (extraRoom < 0.0f) extraRoom = 0.0f;
  const float wantedGap = p.minGap + extraRoom;
  const float speedRatio = speed / p.desiredSpeed;
  const float speedPart = speedRatio * speedRatio * speedRatio * speedRatio;
  const float gapRatio = wantedGap / gap;
  const float gapPart = gapRatio * gapRatio;
  return p.maxAccel * (1.0f - speedPart - gapPart);
}

// ===== One time step =====
inline void stepCar(float& distance, float& speed, float acceleration, float dt) {
  speed += acceleration * dt;
  if (speed < 0.0f) speed = 0.0f;
  distance += speed * dt;
}

#endif
