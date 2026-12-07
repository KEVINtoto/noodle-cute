use noodle_cute::layout::Layout;
use noodle_cute::tensor::Tensor;
use noodle_cute::{int_tuple, tuple};

fn main() {
    let mut data = [7i32];
    let layout = Layout::new(int_tuple![0i32, 1i32], int_tuple![1i32, 1i32]);
    let mut tensor = Tensor::from_slice_mut(&mut data, layout);
    tensor.try_set(tuple![.., 0i32], 99);
}
