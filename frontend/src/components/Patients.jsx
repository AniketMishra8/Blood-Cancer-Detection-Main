import { useEffect, useState } from 'react';
import toast from 'react-hot-toast';
import { getPatients, createPatient, deletePatient as apiDeletePatient } from '../api/client';

export default function Patients() {
  const [patients, setPatients] = useState([]);
  const [form, setForm] = useState({ name: '', age: '', gender: '', blood_group: '', contact: '', medical_history: '' });

  useEffect(() => { loadPatients(); }, []);

  async function loadPatients() {
    try { setPatients(await getPatients()); } catch { /* ignore */ }
  }

  function handleChange(e) {
    setForm({ ...form, [e.target.name]: e.target.value });
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (!form.name.trim()) { toast.error('Patient name is required'); return; }
    try {
      await createPatient({
        ...form,
        age: form.age ? parseInt(form.age) : null,
        gender: form.gender || null,
        blood_group: form.blood_group || null,
        contact: form.contact || null,
      });
      setForm({ name: '', age: '', gender: '', blood_group: '', contact: '', medical_history: '' });
      toast.success('Patient added successfully');
      loadPatients();
    } catch (err) {
      toast.error(err.message || 'Failed to create patient');
    }
  }

  async function handleDelete(id) {
    if (!confirm('Delete this patient and all their analyses?')) return;
    try {
      await apiDeletePatient(id);
      toast.success('Patient deleted');
      loadPatients();
    } catch (err) {
      toast.error(err.message);
    }
  }

  return (
    <section className="page-enter-active">
      <div className="page-header">
        <h1>Patient Profiles</h1>
        <p>Manage patient information and track their analysis history</p>
      </div>

      <div className="card">
        <div className="section-header"><h3>Add New Patient</h3></div>
        <form onSubmit={handleSubmit}>
          <div className="form-grid">
            <div className="form-group">
              <label>Full Name *</label>
              <input name="name" className="form-control" placeholder="Enter patient name" value={form.name} onChange={handleChange} required />
            </div>
            <div className="form-group">
              <label>Age</label>
              <input name="age" type="number" className="form-control" placeholder="Age" min="0" max="150" value={form.age} onChange={handleChange} />
            </div>
            <div className="form-group">
              <label>Gender</label>
              <select name="gender" className="form-control" value={form.gender} onChange={handleChange}>
                <option value="">Select</option>
                <option value="Male">Male</option>
                <option value="Female">Female</option>
                <option value="Other">Other</option>
              </select>
            </div>
            <div className="form-group">
              <label>Blood Group</label>
              <select name="blood_group" className="form-control" value={form.blood_group} onChange={handleChange}>
                <option value="">Select</option>
                {['A+','A-','B+','B-','AB+','AB-','O+','O-'].map(g => <option key={g}>{g}</option>)}
              </select>
            </div>
            <div className="form-group">
              <label>Contact</label>
              <input name="contact" className="form-control" placeholder="Phone or email" value={form.contact} onChange={handleChange} />
            </div>
            <div className="form-group">
              <label>Medical History</label>
              <input name="medical_history" className="form-control" placeholder="Relevant medical history" value={form.medical_history} onChange={handleChange} />
            </div>
          </div>
          <button type="submit" className="btn btn-primary">
            <span className="btn-icon">{'\u2795'}</span> Add Patient
          </button>
        </form>
      </div>

      <div className="card">
        <div className="section-header">
          <h3>Patient List</h3>
          <span className="badge">{patients.length}</span>
        </div>
        <div className="patient-list">
          {patients.length === 0 ? (
            <p className="empty-state">No patients added yet. Create a patient profile above.</p>
          ) : (
            patients.map(p => (
              <div className="patient-card" key={p.id}>
                <div className="patient-info">
                  <h4>{p.name}</h4>
                  <div className="patient-meta">
                    {p.age && <span>Age: {p.age}</span>}
                    {p.gender && <span>{p.gender}</span>}
                    {p.blood_group && <span>Blood: {p.blood_group}</span>}
                    <span>Analyses: {p.analysis_count || 0}</span>
                  </div>
                </div>
                <div className="patient-actions">
                  <button className="btn btn-danger" onClick={() => handleDelete(p.id)}>Delete</button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </section>
  );
}
