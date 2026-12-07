using UnityEngine;
using Unity.MLAgents.Sensors;

/// <summary>
/// Ray Perception Sensor 3D that also recognises obstacles by hierarchy.
/// In the template the spinning bars ("Cube" under Obstacles/EnemyXX) are Untagged while their parents are tagged
/// "obstacle". The stock sensor only checks the tag of the object it hits, so it sees the bars as untagged objects.
/// This sensor casts exactly the same rays (angles, length, order, output layout) and, when a ray hits an object
/// whose own tag is not detectable, it walks up the parents and reports the first detectable tag it finds.
/// The environment itself (tags, positions, sizes, animations) is not modified.
/// </summary>
[AddComponentMenu("ML Agents/GAI FP 5973377 Ray Sensor")]
public class GAI_FP_5973377_RaySensor : RayPerceptionSensorComponent3D
{
    public override ISensor[] CreateSensors()
    {
        base.CreateSensors(); // builds the stock RayPerceptionSensor (same rays, same output layout)
        ISensor sensor = new ParentTagRaySensor(RaySensor, DetectableTags);
        if (ObservationStacks != 1) sensor = new StackingSensor(sensor, ObservationStacks); // same stacking as the stock component
        return new ISensor[] { sensor };
    }

    sealed class ParentTagRaySensor : ISensor
    {
        readonly RayPerceptionSensor inner;
        readonly System.Collections.Generic.IReadOnlyList<string> tags;

        public ParentTagRaySensor(RayPerceptionSensor inner, System.Collections.Generic.IReadOnlyList<string> tags)
        {
            this.inner = inner;
            this.tags = tags;
        }

        public void Update()
        {
            inner.Update();
            var rays = inner.RayPerceptionOutput.RayOutputs;
            if (rays == null) return;
            for (int i = 0; i < rays.Length; i++)
            {
                if (!rays[i].HasHit || rays[i].HitTaggedObject || rays[i].HitGameObject == null) continue;
                int tagIndex = ParentTagIndex(rays[i].HitGameObject.transform.parent);
                if (tagIndex < 0) continue;
                rays[i].HitTaggedObject = true;
                rays[i].HitTagIndex = tagIndex;
            }
        }

        int ParentTagIndex(Transform t)
        {
            for (; t != null; t = t.parent)
                for (int j = 0; j < tags.Count; j++)
                    if (!string.IsNullOrEmpty(tags[j]) && t.CompareTag(tags[j])) return j;
            return -1;
        }

        public int Write(ObservationWriter writer) => inner.Write(writer);
        public ObservationSpec GetObservationSpec() => inner.GetObservationSpec();
        public string GetName() => inner.GetName();
        public void Reset() => inner.Reset();
        public byte[] GetCompressedObservation() => inner.GetCompressedObservation();
        public CompressionSpec GetCompressionSpec() => inner.GetCompressionSpec();
    }
}
