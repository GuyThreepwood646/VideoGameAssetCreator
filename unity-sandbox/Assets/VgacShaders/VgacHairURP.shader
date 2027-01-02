// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Runtime Forge LLC. MIT licence, on purpose: the backend copies this file into your game project, so it must
// not carry the app's GPL. You may use, copy, change and distribute it, in any project including commercial games, as long as this
// notice stays in the file. It is provided "as is", without warranty of any kind.
// VgacHairURP Version 1
// Hair shader for Video Game Asset Creator characters, Universal Render Pipeline (VGAC/Hair is the built-in one).
//
// Lighting: URP's own Lit lighting (the body's) with the hair's colour, normal map and occlusion and a lowered
// smoothness, so the hair matches the hairline the body material keeps; on top, two highlights shifted along each
// strand (Kajiya-Kay as Scheuermann 2004 used it for hair): a pale one toward the tips and one in the hair's own colour
// toward the roots, both broken up by the flow map's strand noise.
// Flow map (hair_flow.png): R the strand direction along the texture's u, G along v (up), each 0.5 + 0.5 x; B how much
// of the hair shading a texel gets (1 hair, fading to 0 at the region's edge, where it shades as the body does);
// A a strand noise for the shift (0.5 none).
Shader "VGAC/HairURP"
{
    Properties
    {
        _MainTex ("Hair colour", 2D) = "white" {}
        [Normal] _BumpMap ("Normal map", 2D) = "bump" {}
        _OcclusionMap ("Occlusion", 2D) = "white" {}
        _OcclusionStrength ("Occlusion strength", Range(0, 1)) = 1
        _MetallicGlossMap ("Metal (R) and smoothness (A)", 2D) = "black" {}
        _FlowMap ("Flow map (strand direction)", 2D) = "gray" {}
        _SpecColor1 ("Primary highlight colour", Color) = (1, 1, 1, 1)
        _SpecStrength1 ("Primary highlight strength", Range(0, 2)) = 0.25
        _SpecExp1 ("Primary highlight sharpness", Range(4, 512)) = 80
        _Shift1 ("Primary shift (toward the tips)", Range(-1, 1)) = 0.12
        _SpecStrength2 ("Secondary highlight strength", Range(0, 2)) = 0.3
        _SpecExp2 ("Secondary highlight sharpness", Range(4, 256)) = 16
        _IsoKeep ("Round highlight kept (smoothness factor)", Range(0, 1)) = 0.35
        _Shift2 ("Secondary shift (toward the roots)", Range(-1, 1)) = -0.12
        _ShiftNoise ("Shift noise", Range(0, 1)) = 0.35
        _FlowSign ("Flow v sign", Float) = 1
        _HasFlow ("A flow map is assigned", Float) = 0
        _MetalKeep ("Metal kept in the hair (1 when it shares the body's textures)", Range(0, 1)) = 0
    }
    SubShader
    {
        // a project without URP skips this SubShader instead of failing to compile it
        PackageRequirements { "com.unity.render-pipelines.universal" }
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" "RenderPipeline" = "UniversalPipeline" }
        LOD 300

        // one material block for every pass, so the SRP Batcher takes the shader
        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
        CBUFFER_START(UnityPerMaterial)
            float4 _MainTex_ST;
            half4 _SpecColor1;
            half _OcclusionStrength, _SpecStrength1, _SpecExp1, _Shift1, _SpecStrength2, _SpecExp2, _Shift2,
                 _ShiftNoise, _FlowSign, _IsoKeep, _MetalKeep, _HasFlow;
        CBUFFER_END
        ENDHLSL

        Pass
        {
            Name "ForwardLit"
            // forward only, so it is drawn under Deferred rendering too
            Tags { "LightMode" = "UniversalForwardOnly" }

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 3.0
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            #pragma multi_compile _ _FORWARD_PLUS  // the same loop under its name before Unity 6.1
            #pragma multi_compile_fragment _ LOD_FADE_CROSSFADE
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_BLENDING
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_BOX_PROJECTION
            #pragma multi_compile_fragment _ _REFLECTION_PROBE_ATLAS
            #pragma multi_compile_fog
            #pragma multi_compile_instancing

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
            #if defined(LOD_FADE_CROSSFADE)
                #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/LODCrossFade.hlsl"
            #endif

            TEXTURE2D(_MainTex); SAMPLER(sampler_MainTex);
            TEXTURE2D(_BumpMap); SAMPLER(sampler_BumpMap);
            TEXTURE2D(_OcclusionMap); SAMPLER(sampler_OcclusionMap);
            TEXTURE2D(_MetallicGlossMap); SAMPLER(sampler_MetallicGlossMap);
            TEXTURE2D(_FlowMap); SAMPLER(sampler_FlowMap);

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS : NORMAL;
                float4 tangentOS : TANGENT;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 positionWS : TEXCOORD1;
                half3 normalWS : TEXCOORD2;
                half4 tangentWS : TEXCOORD3;
                half fog : TEXCOORD4;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings vert(Attributes v)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                VertexPositionInputs p = GetVertexPositionInputs(v.positionOS.xyz);
                VertexNormalInputs n = GetVertexNormalInputs(v.normalOS, v.tangentOS);
                o.positionCS = p.positionCS;
                o.positionWS = p.positionWS;
                o.uv = TRANSFORM_TEX(v.uv, _MainTex);
                o.normalWS = n.normalWS;
                o.tangentWS = half4(n.tangentWS, v.tangentOS.w * GetOddNegativeScale());
                o.fog = ComputeFogFactor(p.positionCS.z);
                return o;
            }

            // Kajiya-Kay: the highlight of a thread along T for the half vector H is sin(T, H) raised to a power.
            half StrandSpec(float3 T, float3 N, float shift, float3 H, half expo)
            {
                float3 t = normalize(T + shift * N);
                float dotTH = dot(t, H);
                float sinTH = sqrt(saturate(1.0 - dotTH * dotTH));
                float dirAtten = smoothstep(-1.0, 0.0, dotTH);
                return dirAtten * pow(sinTH, expo);
            }

            half3 HairSpec(Light light, float3 T, float3 N, float3 V, half3 albedo, float noise)
            {
                float3 H = SafeNormalize(light.direction + V);
                half spec1 = StrandSpec(T, N, _Shift1 + noise, H, _SpecExp1) * _SpecStrength1;
                half spec2 = StrandSpec(T, N, _Shift2 + noise, H, _SpecExp2) * _SpecStrength2;
                // the strands shadow each other: the highlight fades where the light grazes the surface
                half shadowing = saturate(saturate(dot(N, light.direction)) * 1.5 + 0.1);
                return (spec1 * _SpecColor1.rgb + spec2 * albedo) * light.color
                       * (light.distanceAttenuation * light.shadowAttenuation * shadowing);
            }

            half4 frag(Varyings i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
            #if defined(LOD_FADE_CROSSFADE)
                LODFadeCrossFade(i.positionCS);
            #endif
                half3 albedo = SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, i.uv).rgb;
                half3 nts = UnpackNormal(SAMPLE_TEXTURE2D(_BumpMap, sampler_BumpMap, i.uv));
                half ao = lerp(1.0, SAMPLE_TEXTURE2D(_OcclusionMap, sampler_OcclusionMap, i.uv).g, _OcclusionStrength);
                half4 ms = SAMPLE_TEXTURE2D(_MetallicGlossMap, sampler_MetallicGlossMap, i.uv);
                half4 f = SAMPLE_TEXTURE2D(_FlowMap, sampler_FlowMap, i.uv);
                half hair = lerp(1.0, f.b, _HasFlow);

                half3 bitangent = i.tangentWS.w * cross(i.normalWS, i.tangentWS.xyz);
                half3x3 tbn = half3x3(i.tangentWS.xyz, bitangent, i.normalWS);

                InputData input = (InputData)0;
                input.positionWS = i.positionWS;
                input.positionCS = i.positionCS;
                input.normalWS = NormalizeNormalPerPixel(TransformTangentToWorld(nts, tbn));
                input.viewDirectionWS = GetWorldSpaceNormalizeViewDir(i.positionWS);
                input.shadowCoord = TransformWorldToShadowCoord(i.positionWS);
                input.fogCoord = i.fog;
                input.bakedGI = SampleSH(input.normalWS);
                input.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(i.positionCS);
                input.shadowMask = half4(1, 1, 1, 1);

                SurfaceData s = (SurfaceData)0;
                s.albedo = albedo;
                // inside the hair the metal is dropped, as VGAC/Hair does, unless kept (a shared texture's metal tints dark hair)
                s.metallic = ms.r * lerp(1.0, _MetalKeep, hair);
                s.smoothness = ms.a * lerp(1.0, _IsoKeep, hair);
                s.occlusion = ao;
                s.alpha = 1;
                half4 c = UniversalFragmentPBR(input, s);

                float2 d = f.rg * 2.0 - 1.0;
                d.y *= _FlowSign;
                float3 N = input.normalWS;
                float3 V = input.viewDirectionWS;
                float3 T = d.x * i.tangentWS.xyz + d.y * bitangent;
                // not projected onto N: N has the normal map's and the mesh's facets, which would cut the highlight into tiles
                T = normalize(T + 1e-5);
                float noise = (f.a * 2.0 - 1.0) * _ShiftNoise;

                half3 spec = HairSpec(GetMainLight(input.shadowCoord, i.positionWS, input.shadowMask), T, N, V, albedo, noise);
            #if defined(_ADDITIONAL_LIGHTS) || USE_CLUSTER_LIGHT_LOOP || USE_FORWARD_PLUS
                InputData inputData = input;  // LIGHT_LOOP reads it by this name in Forward+
                uint count = GetAdditionalLightsCount();
                #if USE_CLUSTER_LIGHT_LOOP || USE_FORWARD_PLUS
                for (uint d0 = 0; d0 < min(URP_FP_DIRECTIONAL_LIGHTS_COUNT, MAX_VISIBLE_LIGHTS); d0++)
                    spec += HairSpec(GetAdditionalLight(d0, i.positionWS, input.shadowMask), T, N, V, albedo, noise);
                #endif
                LIGHT_LOOP_BEGIN(count)
                    spec += HairSpec(GetAdditionalLight(lightIndex, i.positionWS, input.shadowMask), T, N, V, albedo, noise);
                LIGHT_LOOP_END
            #endif
                c.rgb += spec * hair * lerp(0.6, 1.0, ms.a) * ao;
                c.rgb = MixFog(c.rgb, i.fog);
                return half4(c.rgb, 1);
            }
            ENDHLSL
        }

        Pass
        {
            Name "ShadowCaster"
            Tags { "LightMode" = "ShadowCaster" }
            ZWrite On
            ColorMask 0

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #pragma multi_compile_vertex _ _CASTING_PUNCTUAL_LIGHT_SHADOW
            #pragma multi_compile_fragment _ LOD_FADE_CROSSFADE
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/CommonMaterial.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Shadows.hlsl"
            #if defined(LOD_FADE_CROSSFADE)
                #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/LODCrossFade.hlsl"
            #endif

            float3 _LightDirection;
            float3 _LightPosition;

            struct Attributes { float4 positionOS : POSITION; float3 normalOS : NORMAL; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings { float4 positionCS : SV_POSITION; };

            Varyings vert(Attributes v)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(v);
                float3 p = TransformObjectToWorld(v.positionOS.xyz);
                float3 n = TransformObjectToWorldNormal(v.normalOS);
            #if _CASTING_PUNCTUAL_LIGHT_SHADOW
                float3 dir = normalize(_LightPosition - p);
            #else
                float3 dir = _LightDirection;
            #endif
                o.positionCS = ApplyShadowClamping(TransformWorldToHClip(ApplyShadowBias(p, n, dir)));
                return o;
            }

            half4 frag(Varyings i) : SV_Target
            {
            #if defined(LOD_FADE_CROSSFADE)
                LODFadeCrossFade(i.positionCS);
            #endif
                return 0;
            }
            ENDHLSL
        }

        Pass
        {
            Name "DepthOnly"
            Tags { "LightMode" = "DepthOnly" }
            ZWrite On
            ColorMask R

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #pragma multi_compile_fragment _ LOD_FADE_CROSSFADE
            #if defined(LOD_FADE_CROSSFADE)
                #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/LODCrossFade.hlsl"
            #endif

            struct Attributes { float4 positionOS : POSITION; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings { float4 positionCS : SV_POSITION; UNITY_VERTEX_OUTPUT_STEREO };

            Varyings vert(Attributes v)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.positionCS = TransformObjectToHClip(v.positionOS.xyz);
                return o;
            }

            half frag(Varyings i) : SV_Target
            {
            #if defined(LOD_FADE_CROSSFADE)
                LODFadeCrossFade(i.positionCS);
            #endif
                return i.positionCS.z;
            }
            ENDHLSL
        }

        Pass
        {
            Name "DepthNormalsOnly"
            Tags { "LightMode" = "DepthNormalsOnly" }
            ZWrite On

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing
            #pragma multi_compile_fragment _ _GBUFFER_NORMALS_OCT
            #pragma multi_compile_fragment _ LOD_FADE_CROSSFADE
            #if defined(LOD_FADE_CROSSFADE)
                #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/LODCrossFade.hlsl"
            #endif

            struct Attributes { float4 positionOS : POSITION; float3 normalOS : NORMAL; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings { float4 positionCS : SV_POSITION; float3 normalWS : TEXCOORD0; UNITY_VERTEX_OUTPUT_STEREO };

            Varyings vert(Attributes v)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.positionCS = TransformObjectToHClip(v.positionOS.xyz);
                o.normalWS = TransformObjectToWorldNormal(v.normalOS);
                return o;
            }

            half4 frag(Varyings i) : SV_Target
            {
            #if defined(LOD_FADE_CROSSFADE)
                LODFadeCrossFade(i.positionCS);
            #endif
            #if defined(_GBUFFER_NORMALS_OCT)
                // octahedral, as URP's own passes write it in this mode
                float2 oct = PackNormalOctQuadEncode(normalize(i.normalWS));
                return half4(PackFloat2To888(saturate(oct * 0.5 + 0.5)), 0);
            #else
                return half4(NormalizeNormalPerPixel(i.normalWS), 0);
            #endif
            }
            ENDHLSL
        }
    }

    FallBack "Hidden/Universal Render Pipeline/FallbackError"
}
