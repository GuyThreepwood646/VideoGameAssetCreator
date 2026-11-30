// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Runtime Forge LLC. MIT licence, on purpose: the backend copies this file into your game project, so it must
// not carry the app's GPL. You may use, copy, change and distribute it, in any project including commercial games, as long as this
// notice stays in the file. It is provided "as is", without warranty of any kind.
// VgacDrive Version 1
// A small drive for wheeled vehicles made by Video Game Asset Creator, with Unity's built-in WheelColliders and input.
// It sits on the "<Name> (drive)" prefab: put that above ground that has a collider and press Play. Arrow keys or
// W A S D drive and steer, Space brakes. To drive it from your own code, untick Use Keys and set Throttle, Steering
// (-1 to 1, positive is right) and Brake.
//
// The VGAC importer calls Setup once. Every figure there comes from the model's own size and from gravity, with no
// fixed lengths, so a toy and a lorry behave alike; change any of them on the component or the WheelColliders.
using System;
using UnityEngine;
#if !ENABLE_LEGACY_INPUT_MANAGER && ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

[DisallowMultipleComponent]
[RequireComponent(typeof(Rigidbody))]
public class VgacDrive : MonoBehaviour
{
    public const string Version = "1";

    [Serializable]
    public class Wheel
    {
        public WheelCollider collider;
        public Transform visual;       // the wheel's node in the model, moved to where the WheelCollider is
        public Quaternion restOffset;  // the node's turn relative to the WheelCollider as built
        public bool steer;
        public bool drive;
    }

    public Wheel[] wheels = new Wheel[0];
    [Tooltip("Total torque at the driven wheels, newton metres.")] public float motorTorque;
    [Tooltip("Total braking torque, newton metres.")] public float brakeTorque;
    [Tooltip("The motor stops pushing at this speed, metres a second.")] public float topSpeed;
    [Tooltip("Front wheel turn at low speed, degrees.")] public float maxSteerAngle = 30f;
    [Tooltip("How hard it may corner, as a share of gravity: the steering eases off with speed to keep it upright.")]
    public float cornering = 0.4f;
    public float wheelbase;

    [Header("Input")]
    public bool useKeys = true;
    [Range(-1f, 1f)] public float throttle;
    [Range(-1f, 1f)] public float steering;
    public bool brake;

    Rigidbody body;

    // Density of the box round the model, kilograms a cubic metre (a 4.5 metre car comes to about a tonne and a half).
    const float Density = 100f;
    const float TravelShare = 0.3f;     // suspension travel, as a share of the wheel's radius; it rests half way
    const float DampingRatio = 0.7f;
    const float AccelShare = 0.3f;      // acceleration and braking, as shares of gravity
    const float BrakeShare = 0.6f;

    // visuals: the wheels' nodes, each centred on its wheel. size: the model's box. All in the model's frame, +Z forward,
    // with this object at the origin and unturned.
    public void Setup(Transform[] visuals, float[] radii, bool[] steer, bool[] drive, Bounds size)
    {
        float g = Physics.gravity.magnitude;
        body = GetComponent<Rigidbody>();
        body.mass = Mathf.Max(0.5f, size.size.x * size.size.y * size.size.z * Density);
        body.interpolation = RigidbodyInterpolation.Interpolate;
        body.collisionDetectionMode = CollisionDetectionMode.Continuous;

        var holder = new GameObject("WheelColliders").transform;
        holder.SetParent(transform, false);
        wheels = new Wheel[visuals.Length];
        float share = body.mass / visuals.Length, radius = 0f, front = float.MinValue, back = float.MaxValue;
        Vector3 middle = Vector3.zero;
        for (int i = 0; i < visuals.Length; i++)
        {
            float r = radii[i], travel = TravelShare * r;
            var centre = visuals[i].position;
            var go = new GameObject(visuals[i].name + " collider");
            go.transform.SetParent(holder, false);
            // The wheel rests half way along its travel (targetPosition 0.5), where it was modelled.
            go.transform.position = centre + Vector3.up * (travel * 0.5f);
            var wc = go.AddComponent<WheelCollider>();
            wc.radius = r;
            wc.center = Vector3.zero;
            wc.mass = body.mass * 0.02f;
            wc.suspensionDistance = travel;
            wc.forceAppPointDistance = 0f;
            float stiffness = share * g / (travel * 0.5f);
            wc.suspensionSpring = new JointSpring { spring = stiffness, damper = 2f * DampingRatio * Mathf.Sqrt(stiffness * share), targetPosition = 0.5f };
            // Unity's default (0.25) suits a car; the same slowing for another size goes with mass and radius squared.
            wc.wheelDampingRate = 0.25f * body.mass * r * r / (1500f * 0.12f);
            wheels[i] = new Wheel
            {
                collider = wc, visual = visuals[i], steer = steer[i], drive = drive[i],
                restOffset = Quaternion.Inverse(go.transform.rotation) * visuals[i].rotation,
            };
            radius += r / visuals.Length;
            middle += centre / visuals.Length;
            front = Mathf.Max(front, centre.z);
            back = Mathf.Min(back, centre.z);
        }
        wheelbase = front - back;
        body.centerOfMass = new Vector3(0f, middle.y + 0.25f * radius, middle.z);
        motorTorque = body.mass * AccelShare * g * radius;
        brakeTorque = body.mass * BrakeShare * g * radius;
        topSpeed = 2.2f * Mathf.Sqrt(g * size.size.z);
    }

    void Awake() => body = GetComponent<Rigidbody>();

    void Start()
    {
        // More physics sub-steps keep small and slow vehicles steady.
        if (wheels.Length > 0 && wheels[0].collider != null) wheels[0].collider.ConfigureVehicleSubsteps(topSpeed * 0.3f, 12, 15);
    }

    public float ForwardSpeed =>
#if UNITY_6000_0_OR_NEWER
        Vector3.Dot(body.linearVelocity, transform.forward);
#else
        Vector3.Dot(body.velocity, transform.forward);
#endif

    void FixedUpdate()
    {
        if (useKeys) ReadKeys();
        float speed = ForwardSpeed, slow = 0.03f * topSpeed;
        float turn = maxSteerAngle;
        if (Mathf.Abs(speed) > slow)
            turn = Mathf.Min(turn, Mathf.Rad2Deg * Mathf.Atan(wheelbase * cornering * Physics.gravity.magnitude / (speed * speed)));
        // Pushing against the way it rolls brakes first.
        bool braking = brake || (throttle * speed < 0f && Mathf.Abs(speed) > slow);
        bool pushing = !braking && Mathf.Abs(throttle) > 0.01f;
        int driven = 0;
        foreach (var w in wheels) if (w.drive) driven++;
        // Braking when asked to, holding when stood still, and a light drag when left to roll.
        float hold = braking || (!pushing && Mathf.Abs(speed) < slow) ? 1f : pushing ? 0f : 0.05f;
        if (pushing) body.WakeUp();
        foreach (var w in wheels)
        {
            w.collider.steerAngle = w.steer ? turn * steering : 0f;
            w.collider.motorTorque = pushing && w.drive && Mathf.Abs(speed) < topSpeed ? throttle * motorTorque / Mathf.Max(1, driven) : 0f;
            w.collider.brakeTorque = hold * brakeTorque / Mathf.Max(1, wheels.Length);
        }
    }

    void Update()
    {
        foreach (var w in wheels)
        {
            if (w.collider == null || w.visual == null) continue;
            w.collider.GetWorldPose(out var position, out var rotation);
            // The physics leaves a wheel a few millimetres into the ground whatever its size, which shows on a small one:
            // it is drawn resting on the point it touches.
            if (w.collider.GetGroundHit(out var hit))
            {
                var up = w.collider.transform.up;
                position += up * (w.collider.radius - Vector3.Dot(position - hit.point, up));
            }
            w.visual.SetPositionAndRotation(position, rotation * w.restOffset);
        }
    }

    void ReadKeys()
    {
#if ENABLE_LEGACY_INPUT_MANAGER
        throttle = Input.GetAxis("Vertical");
        steering = Input.GetAxis("Horizontal");
        brake = Input.GetKey(KeyCode.Space);
#elif ENABLE_INPUT_SYSTEM
        var k = Keyboard.current;
        if (k == null) return;
        throttle = (k.wKey.isPressed || k.upArrowKey.isPressed ? 1f : 0f) - (k.sKey.isPressed || k.downArrowKey.isPressed ? 1f : 0f);
        steering = (k.dKey.isPressed || k.rightArrowKey.isPressed ? 1f : 0f) - (k.aKey.isPressed || k.leftArrowKey.isPressed ? 1f : 0f);
        brake = k.spaceKey.isPressed;
#endif
    }
}
