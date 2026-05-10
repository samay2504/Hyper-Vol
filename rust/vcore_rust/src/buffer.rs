use anyhow::{ensure, Result};

#[derive(Debug, Clone)]
pub struct RingBuffer {
    values: Vec<f64>,
    capacity: usize,
    head: usize,
    len: usize,
}

impl RingBuffer {
    pub fn new(capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "ring buffer capacity must be positive");
        Ok(Self {
            values: vec![0.0; capacity],
            capacity,
            head: 0,
            len: 0,
        })
    }

    pub fn push(&mut self, value: f64) {
        self.values[self.head] = value;
        self.head = (self.head + 1) % self.capacity;
        self.len = self.len.saturating_add(1).min(self.capacity);
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_full(&self) -> bool {
        self.len == self.capacity
    }

    pub fn last(&self) -> Option<f64> {
        if self.len == 0 {
            return None;
        }
        let index = if self.head == 0 { self.capacity - 1 } else { self.head - 1 };
        Some(self.values[index])
    }

    pub fn to_vec(&self) -> Vec<f64> {
        if self.len == 0 {
            return Vec::new();
        }
        let mut ordered = Vec::with_capacity(self.len);
        let start = if self.len == self.capacity { self.head } else { 0 };
        for offset in 0..self.len {
            let index = (start + offset) % self.capacity;
            ordered.push(self.values[index]);
        }
        ordered
    }

    pub fn mean(&self) -> Option<f64> {
        if self.len == 0 {
            return None;
        }
        let mut sum = 0.0;
        for value in self.iter() {
            sum += value;
        }
        Some(sum / self.len as f64)
    }

    pub fn iter(&self) -> impl Iterator<Item = f64> + '_ {
        let ordered = self.to_vec();
        ordered.into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::RingBuffer;

    #[test]
    fn wraps_around_in_order() {
        let mut buffer = RingBuffer::new(3).expect("buffer");
        buffer.push(1.0);
        buffer.push(2.0);
        buffer.push(3.0);
        buffer.push(4.0);
        assert_eq!(buffer.to_vec(), vec![2.0, 3.0, 4.0]);
        assert_eq!(buffer.last(), Some(4.0));
        assert!(buffer.is_full());
    }
}
